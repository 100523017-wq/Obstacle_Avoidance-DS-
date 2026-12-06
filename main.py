"""
  DS drives the Franka Panda in MuJoCo (closed loop).

At every control step (500 Hz = MuJoCo's timestep):
    1. read the TCP position x, hand orientation R, joint angles q and Jacobians Jp, Jr from MuJoCo
    2. x_dot = M(x) f(x), limited to 1.7 m/s                      (modulated DS, ds_controller.py)
    3. q_dot = J_p^+ x_dot  (+ orientation and posture in the null space), joint speed/position limits
    4. send it to the robot: the joint velocities are integrated, q <- q + q_dot dt, and MuJoCo updates
       the robot (kinematic simulation: the robot executes the commanded joint velocities exactly,
       as with an ideal low-level joint velocity controller).

    python main.py

Runs the 8 start points of robot_setup.py, prints the checks (path, joint limits, speeds, clearance
of the real gripper/arm to the ball, convergence), saves the figures, then replays the runs in the
viewer in real time (record the screen for the demonstration video).
"""
import os
import time

import matplotlib.pyplot as plt
import numpy as np

import robot_setup as rs
from collision_geometry import PandaCollisionModel
from ds_controller import DSController, gripper_down
from lpv_ds import simulate
from panda_kinematics_np import EE_OFFSET, PandaKinematics


# CONFIG

V_MAX = 1.7             # [m/s] Franka Panda end-effector speed limit
A_MAX = 13.0            # [m/s^2] Franka Panda end-effector acceleration limit (limits speed increases)
T_MAX = 10.0            # [s] maximum duration of each run
RUNS = None             # None = all start points, or a list of indices, e.g. [0, 2, 3]
SHOW_VIEWER = True      # replay the runs in the MuJoCo viewer
VIEWER_SPEED = 1.0      # replay speed (1.0 = real time; e.g. 0.5 for a slow-motion close-up)
ARM_DOF = 7
CLEAR_EVERY = 5         # compute the exact clearance every N control steps



# The simulated robot (MuJoCo)

class MujocoRobot:
    def __init__(self, model):
        import mujoco
        self.mj, self.m = mujoco, model
        self.d = mujoco.MjData(model)
        self.dt = model.opt.timestep
        self.hand = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 'hand')
        self.jacp = np.zeros((3, model.nv)); self.jacr = np.zeros((3, model.nv))
        # collision geoms of the robot (group 3) and the obstacle geom, for mj_geomDistance
        self.ball_geom = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, 'obstacle')
        self.robot_geoms = [(g, mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, model.geom_bodyid[g]))
                            for g in range(model.ngeom) if model.geom_group[g] == 3]
        self.has_geom_distance = hasattr(mujoco, 'mj_geomDistance')

    def reset(self, q):
        self.mj.mj_resetData(self.m, self.d)
        self.d.qpos[:ARM_DOF] = q; self.d.qpos[ARM_DOF:ARM_DOF + 2] = 0.0   # fingers closed
        self.mj.mj_forward(self.m, self.d)

    def read(self):
        """Measured state: q, q_dot, TCP position x, hand rotation R, Jacobians Jp, Jr (mj_jac)."""
        d = self.d
        R = d.xmat[self.hand].reshape(3, 3).copy()
        x = d.xpos[self.hand] + R @ EE_OFFSET
        self.mj.mj_jac(self.m, d, self.jacp, self.jacr, x, self.hand)
        return (d.qpos[:ARM_DOF].copy(), d.qvel[:ARM_DOF].copy(), x, R,
                self.jacp[:, :ARM_DOF].copy(), self.jacr[:, :ARM_DOF].copy())

    def apply(self, qd):
        """Send the joint velocities: q <- q + q_dot dt."""
        self.d.qpos[:ARM_DOF] += qd * self.dt
        self.d.qvel[:ARM_DOF] = qd
        self.mj.mj_forward(self.m, self.d)

    def qpos(self):
        return self.d.qpos.copy()

    def mj_clearance(self):
        """Distance robot collision geoms <-> ball, from MuJoCo itself (per body, min)."""
        if not self.has_geom_distance:
            return None
        out, fromto = {}, np.zeros(6)
        try:
            for g, body in self.robot_geoms:
                dist = self.mj.mj_geomDistance(self.m, self.d, g, self.ball_geom, 1.0, fromto)
                out[body] = min(out.get(body, np.inf), dist)
        except Exception as e:   # older MuJoCo / different signature: skip the cross-check (K3)
            print(f'  (mj_geomDistance unavailable: {e}; K3 cross-check skipped)')
            self.has_geom_distance = False
            return None
        return out



def run_all(backend, task, kin, cm, runs):
    ball, att = task['ball'], task['f'].att
    ctrl = DSController(task['f_mod'], kin.q_min, kin.q_max, rs.QD_MAX, v_max=V_MAX, a_max=A_MAX,
                        dt=backend.dt, R_des=gripper_down(task['gripper_yaw']), q_rest=kin.q_home)
    logs = []
    for j in runs:
        backend.reset(task['start_q'][j]); ctrl.reset()
        L = {k: [] for k in ('t', 'x', 'q', 'qvel', 'qd_cmd', 's_cart', 's_joint', 'qpos_full')}
        C, C_mj, t_conv = [], [], None
        n_steps = int(T_MAX / backend.dt)
        t0 = time.perf_counter()
        for i in range(n_steps):
            q, qvel, x, R, Jp, Jr = backend.read()
            qd, info = ctrl(x, R, Jp, Jr, q)
            for k, v in (('t', i * backend.dt), ('x', x), ('q', q), ('qvel', qvel), ('qd_cmd', qd),
                         ('s_cart', info['s_cart']), ('s_joint', info['s_joint']), ('qpos_full', backend.qpos())):
                L[k].append(v)
            if i % CLEAR_EVERY == 0:
                C.append((i * backend.dt, cm.distances(kin.body_poses(q, 0.0), ball.center, ball.axes[0])))
                if i % (5 * CLEAR_EVERY) == 0:
                    cmj = backend.mj_clearance()
                    if cmj is not None:
                        C_mj.append((C[-1][1], cmj))
            # stop 0.3 s after converging (TCP within 0.5 mm of x* and almost still)
            if t_conv is None and np.linalg.norm(x - att) < 5e-4 and np.linalg.norm(qvel) < 1e-2:
                t_conv = i * backend.dt
            if t_conv is not None and i * backend.dt > t_conv + 0.3:
                break
            backend.apply(qd)
        L = {k: np.array(v) for k, v in L.items()}
        L['clear_t'] = np.array([c[0] for c in C])
        L['clear'] = {b: np.array([c[1][b] for c in C]) for b in C[0][1]}
        L['clear_mj'] = C_mj
        L['t_conv'] = t_conv
        L['label'] = task['labels'][j]
        L['wall'] = time.perf_counter() - t0
        logs.append(L)
        print(f'  run {task["labels"][j]:11s}: {len(L["t"])} steps, converged at '
              f'{"%.2f s" % t_conv if t_conv is not None else "NOT CONVERGED"} ({L["wall"]:.1f} s wall time)')
    return logs


def report(name, ok, msg):
    print(f'  [{"PASS" if ok else "FAIL"}] {name}: {msg}')
    return bool(ok)


def evaluate(task, logs, kin, runs):
    print('\n Final checks')
    res = []
    att, obs = task['f'].att, task['obs']
    # ideal TCP paths (point simulation of the same modulated DS, speed limited) for comparison
    f_sat = lambda X: (lambda F: F * np.minimum(1, V_MAX / np.maximum(np.linalg.norm(F, axis=0), 1e-12)))(task['f_mod'](X))
    ideal, _, _ = simulate(task['starts'][:, runs], f_sat, dt=0.001, tol=1e-4, i_max=10000)
    dev = []
    for k, L in enumerate(logs):
        P = ideal[:, :, k].T
        dev.append(max(np.min(np.linalg.norm(P - x, axis=1)) for x in L['x'][::5]))
    res.append(report('R1 TCP follows the expected path', max(dev) < 0.01,
                      'max distance to the ideal path [mm]: ' + ', '.join(f'{1000 * v:.1f}' for v in dev)))
    qmin = min(np.min(np.r_[(L['q'] - kin.q_min).ravel(), (kin.q_max - L['q']).ravel()]) for L in logs)
    res.append(report('R2 joint position limits respected', qmin > 0, f'min distance to a limit {qmin:.3f} rad'))
    vr = max(np.max(np.abs(L['qvel']) / rs.QD_MAX) for L in logs)
    res.append(report('R3 joint velocity limits respected', vr <= 1.05, f'max |q_dot_i| / limit_i = {vr:.3f}'))
    vee = max(np.max(np.linalg.norm(np.diff(L['x'], axis=0), axis=1)) / (L['t'][1] - L['t'][0]) for L in logs)
    res.append(report('R4 TCP speed <= v_max', vee <= 1.05 * V_MAX, f'max {vee:.2f} m/s (limit {V_MAX})'))
    grip = min(min(L['clear'][b].min() for b in ('hand', 'left_finger', 'right_finger')) for L in logs)
    arm = min((L['clear'][b].min(), b) for L in logs for b in L['clear'] if b.startswith('link'))
    res.append(report('R5 the real gripper never touches the ball', grip > 0, f'min clearance {100 * grip:.1f} cm'))
    res.append(report('R6 no arm link touches the ball', arm[0] > 0, f'min clearance {100 * arm[0]:.1f} cm ({arm[1]})'))
    gmin = min(obs.gamma_many(L['x'].T).min() for L in logs)
    res.append(report('R7 TCP outside the safety ellipsoid', gmin > 1, f'min Gamma = {gmin:.3f}'))
    ferr = [np.linalg.norm(L['x'][-1] - att) for L in logs]
    res.append(report('R8 convergence to x*', all(L['t_conv'] is not None for L in logs) and max(ferr) < 1e-3,
                      'final error [mm]: ' + ', '.join(f'{1000 * e:.2f}' for e in ferr)))
    pairs = [p for L in logs for p in L['clear_mj']]
    if pairs:
        diff = max(abs(min(a.values()) - min(b.values())) for a, b in pairs)
        res.append(report('K3 clearance: numpy hulls = MuJoCo mj_geomDistance', diff < 2e-3, f'max difference {1000 * diff:.2f} mm'))
    print(f'\n  {sum(res)}/{len(res)} checks passed')
    return ideal



# Figures

def plot_paths(task, logs, ideal):
    ball, obs, att = task['ball'], task['obs'], task['f'].att
    fig = plt.figure(figsize=(16, 7.5))
    cols = plt.cm.tab10(np.arange(10))
    for i, (elev, azim, title) in enumerate([(25, -150, 'TCP paths: measured (solid) vs ideal (dashed)'),
                                            (90, -90, 'Top view')]):
        ax = fig.add_subplot(1, 2, i + 1, projection='3d')
        u, v = np.mgrid[0:2 * np.pi:30j, 0:np.pi:15j]
        r = ball.axes[0]
        ax.plot_surface(ball.center[0] + r * np.cos(u) * np.sin(v), ball.center[1] + r * np.sin(u) * np.sin(v),
                        ball.center[2] + r * np.cos(v), color='tab:red', alpha=0.7, linewidth=0)
        if obs is not ball:
            X, Y, Z = obs.surface_mesh(30, 15)
            ax.plot_wireframe(X, Y, Z, color='orange', alpha=0.25, linewidth=0.5)
        for k, L in enumerate(logs):
            ax.plot(*ideal[:, :, k], '--', color=cols[k % 10], lw=1, alpha=0.6)
            ax.plot(*L['x'].T, color=cols[k % 10], lw=2, label=L['label'])
            ax.scatter(*L['x'][0], color=cols[k % 10], s=30, edgecolor='k', depthshade=False)
        ax.scatter(*att, marker='*', s=250, c='gold', edgecolor='k', depthshade=False, label='attractor')
        P = np.hstack([L['x'].T for L in logs] + [att[:, None]])
        c, rr = (P.min(1) + P.max(1)) / 2, (P.max(1) - P.min(1)).max() / 2 * 1.1
        ax.set(xlim=(c[0] - rr, c[0] + rr), ylim=(c[1] - rr, c[1] + rr), zlim=(c[2] - rr, c[2] + rr),
               xlabel='x [m]', ylabel='y [m]', zlabel='z [m]', title=title)
        ax.set_box_aspect((1, 1, 1)); ax.view_init(elev, azim)
        if elev == 90:
            ax.set_zticks([]); ax.set_zlabel('')
        if i == 0:
            ax.legend(fontsize=8, loc='upper left')
    fig.suptitle('Red: real obstacle (ball). Orange wireframe: safety ellipsoid avoided by the TCP (ball grown by the gripper)')
    fig.tight_layout(); fig.savefig('tcp_paths.png', dpi=130)
    print('Saved tcp_paths.png')


def plot_signals(task, logs, kin):
    att = task['f'].att
    fig, axs = plt.subplots(2, 3, figsize=(18, 9))
    for L in logs:
        t = L['t']
        axs[0, 0].semilogy(t, np.linalg.norm(L['x'] - att, axis=1) + 1e-6, label=L['label'])
        axs[0, 1].plot(t[1:], np.linalg.norm(np.diff(L['x'], axis=0), axis=1) / (t[1] - t[0]))
        g = np.min([L['clear'][b] for b in ('hand', 'left_finger', 'right_finger')], axis=0)
        a = np.min([L['clear'][b] for b in L['clear'] if b.startswith('link')], axis=0)
        axs[0, 2].plot(L['clear_t'], 100 * g)
        axs[1, 0].plot(L['clear_t'], 100 * a)
        qn = (L['q'] - kin.q_min) / (kin.q_max - kin.q_min)
        axs[1, 1].plot(t, qn.min(1), color='tab:blue', lw=0.8); axs[1, 1].plot(t, qn.max(1), color='tab:orange', lw=0.8)
        axs[1, 2].plot(t, np.max(np.abs(L['qvel']) / rs.QD_MAX, axis=1))
    axs[0, 0].set(title='Distance to the attractor $\\|x - x^*\\|$ [m]', xlabel='t [s]'); axs[0, 0].legend(fontsize=7)
    axs[0, 1].axhline(V_MAX, color='r', ls='--'); axs[0, 1].set(title='TCP speed [m/s] (red: 1.7 m/s limit)', xlabel='t [s]')
    axs[0, 2].axhline(0, color='r', ls='--'); axs[0, 2].set(title='Gripper (hand + fingers) clearance to the ball [cm]', xlabel='t [s]')
    axs[1, 0].axhline(0, color='r', ls='--'); axs[1, 0].set(title='Arm links clearance to the ball [cm]', xlabel='t [s]')
    axs[1, 1].axhline(0, color='r', ls='--'); axs[1, 1].axhline(1, color='r', ls='--')
    axs[1, 1].set(title='Joint positions within their limits (0 = min, 1 = max)\nblue: lowest joint, orange: highest joint', xlabel='t [s]')
    axs[1, 2].axhline(1, color='r', ls='--'); axs[1, 2].set(title='max$_i$ |joint velocity| / limit', xlabel='t [s]')
    for a in axs.ravel():
        a.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig('signals.png', dpi=130)
    print('Saved signals.png')



# Replay (viewer) and video

def replay(m, task, logs):
    import mujoco
    import mujoco.viewer
    from viewer_utils import FpsMeter, RateLimiter, free_camera
    d = mujoco.MjData(m)
    dt = logs[0]['t'][1] - logs[0]['t'][0]
    cam = free_camera(0.5 * (task['f'].att + task['ball'].center) + [0, 0, 0.05], distance=1.4, azimuth=200)

    def frames(fps, speed):
        """(qpos, run label) at a fixed frame rate along all runs, plus a 0.7 s pause at the end of each."""
        for L in logs:
            n = len(L['t'])
            for tt in np.arange(0, L['t'][-1], speed / fps):
                yield L['qpos_full'][min(int(round(tt / dt)), n - 1)], L['label']
            for _ in range(int(0.7 * fps)):
                yield L['qpos_full'][-1], L['label']

    if SHOW_VIEWER:
        print(f'\nViewer: replaying the {len(logs)} runs at {VIEWER_SPEED}x (close the window to exit)')
        rate, meter = RateLimiter(60), FpsMeter()
        with mujoco.viewer.launch_passive(m, d) as v:
            v.cam.lookat[:] = cam.lookat; v.cam.distance, v.cam.azimuth, v.cam.elevation = 1.5, 200, -25
            while v.is_running():
                last = None
                for qpos, lab in frames(60, VIEWER_SPEED):
                    if not v.is_running():
                        break
                    if lab != last:
                        print(f'  run: {lab}'); last = lab
                    d.qpos[:] = qpos; mujoco.mj_forward(m, d); v.sync(); meter.tick(); rate.sleep()
        rate.close()



def main(robot=None):
    """robot: optional replacement for MujocoRobot with the same interface (used for testing)."""
    print('Building the task (DS in the robot frame, safety ellipsoid, collision-free start poses) ...')
    task = rs.build_task()
    ball, obs = task['ball'], task['obs']
    print(f'  ball centre {np.round(ball.center, 3)} m, radius {ball.axes[0]} m | safety ellipsoid semi-axes '
          f'{np.round(obs.axes, 3)} m | gripper yaw {np.degrees(task["gripper_yaw"]):.1f} deg')
    xml = os.path.join(rs.MODEL_DIR, 'panda.xml')
    kin, cm = PandaKinematics(xml), PandaCollisionModel(xml)
    runs = list(range(task['starts'].shape[1])) if RUNS is None else list(RUNS)

    # ideal (point) paths drawn in the scene
    x_nom, _, _ = simulate(task['starts'], task['f'], dt=0.002, tol=0.005 * rs.SCALE, i_max=30000)
    x_mod, _, _ = simulate(task['starts'], task['f_mod'], dt=0.002, tol=0.005 * rs.SCALE, i_max=30000)
    if robot is None:
        import mujoco
        from panda_scene import write_scene
        m = mujoco.MjModel.from_xml_path(write_scene(task, x_nom, x_mod))
        backend = MujocoRobot(m)
        print(f'  MuJoCo {mujoco.__version__}, control at {1 / m.opt.timestep:.0f} Hz')
    else:
        m, backend = None, robot
    print('\nRunning the closed loop from every start point ...')
    logs = run_all(backend, task, kin, cm, runs)
    ideal = evaluate(task, logs, kin, runs)
    plot_paths(task, logs, ideal)
    plot_signals(task, logs, kin)
    if m is not None and SHOW_VIEWER:
        replay(m, task, logs)
    return task, logs


if __name__ == '__main__':
    main()
