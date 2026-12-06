
# 3D obstacle avoidance with a learned Dynamical System on a Franka Panda (MuJoCo)

A DS learned from a demonstration is extended to 3D and modulated around an
obstacle: ẋ = M(x) f(x). The modulated DS drives the end-effector of a Franka Panda in MuJoCo through
q̇ = J†(q) ẋ.

## Pipeline

```
MATLAB (Exercise 1)                    Python (this folder)
───────────────────                    ──────────────────────────────────────────────────────────
gui_lpvDS: draw demonstration,         lpv_ds.py      2D LPV-DS  f(x) = Σ γ_k(x)(A_k x + b_k)
learn LPV-DS (QLF)                       │
export_lpvds_for_python.m to 		 │
lpvds_matlab_ref.mat			 │
                                         ▼
                                       ds3d.py        lift to 3D + Lyapunov stability certificate
                                         ▼
                                       robot_setup.py map the DS into the robot workspace (metres),
                                         │            obstacle + gripper safety ellipsoid, start points
                                         ▼
                                       modulation3d.py  Γ(x), n(x), [n,e1,e2], D(x), M(x) = E D Eᵀ
                                         ▼
                                       ds_controller.py ẋ = M f (speed limits) → q̇ = J⁺ẋ (+ null space)
                                         ▼
                                       main.py        closed loop in MuJoCo, checks, figures,
                                                      viewer
```

## Files

| File | Role | Brief |
|---|---|---|
| `export_lpvds_for_python.m` | MATLAB: saves the DS learned in `gui_lpvDS` to `lpvds_matlab_ref.mat` | step 1 |
| `lpvds_matlab_ref.mat` | the learned 2D LPV-DS (GMM, A_k, b_k, attractor, demonstration) | step 1 |
| `lpv_ds.py` | Python port of the LPV-DS (identical to MATLAB to ~1e-14) | step 1 |
| `ds3d.py` | 3D DS: learned planar DS + stable z-dynamics; finds P with A_kᵀP + PA_k < 0 | 2.1 |
| `modulation3d.py` | 3D obstacle (sphere/ellipsoid): Γ(x), n = ∇Γ/‖∇Γ‖, orthonormal [n, e₁, e₂], D(x), M(x) | 2.2, 2.3 |
| `robot_setup.py` | DS → robot frame, ball + gripper-aware safety ellipsoid, collision-free start points, IK | steps 5–6 |
| `ds_controller.py` | speed/acceleration limits, q̇ = J_p⁺ẋ + null-space orientation/posture, joint limits | step 6 |
| `panda_kinematics_np.py` | numpy forward kinematics/Jacobians of the Panda (cross-check of MuJoCo) | 5–6 |
| `collision_geometry.py` | exact distance robot ↔ ball from the collision hulls | 6–7 |
| `panda_scene.py` | builds the MuJoCo scene; standalone: reachability checks of the workspace | step 5 |
| `main.py` | **main script**: DS drives the robot, checks, figures, real-time replay | steps 6–7 |
| `viewer_utils.py` | smooth real-time viewer timing | 7 |
| `models/franka_emika_panda/` | Panda model from MuJoCo Menagerie (Apache-2.0, see its LICENSE) | step 5 |

## Run
In order to run the program, there are some libraries that need to be installed before hand, using 'pip install' in the terminal. Here we list them:
- numpy
- scipy
- matplotlib
- mujoco

To run the program, just execute:

python main.py


It runs the 8 start points (demo start, on path, above, below, two sides, two diagonals), prints the
checks, saves `tcp_paths.png` and `signals.png`, and replays the runs in the MuJoCo viewer
in real time (Tab / Shift+Tab hide the side panels). The demonstration video is a screen recording of
this viewer.

-Workspace check only: `python panda_scene.py`.
- A new DS: learn it in MATLAB (`setup_demo`, `gui_lpvDS`, LPV-DS with QLF). With the GUI still open,
  make this folder MATLAB's current folder and export:
  ```matlab
  cd('<path to this folder>')          
  export_lpvds_for_python               % writes lpvds_matlab_ref.mat next to the script (path printed)
  ```
  The obstacle, start points and safety ellipsoid are recomputed automatically. Check the workspace with
  `python panda_scene.py`, then run `python main.py`.

Main settings: `robot_setup.py` (attractor position, scale, obstacle radius, safety margin) and
`main.py` (speed limits, viewer speed).

Note for newer MATLAB versions: in the Exercise 1 toolbox, line 490 of
`ds-opt/thirdparty/yalmip/extras/yalmip.m` must read `for i = 1:nout(1)`. Without that change, learning
with QLF fails with "Colon operands must be real scalars".

## Placement in the robot workspace (step 5)

The DS (GUI units) is mapped to the robot frame by x_r = x*_r + s·Rz(ψ)·(x_ds − x*_ds), with
s = 0.25 m per GUI unit and ψ = 90°: GUI right → robot's left, GUI up → toward the base. The attractor
x*_r was chosen by running the full closed loop from all 8 start points for each candidate (`robot_setup.py`:
`ATTRACTOR_ROBOT`, `SCALE`, `YAW`):

| x*_r [m] | max gripper tilt | gripper ↔ ball | joint-limit margin | min manipulability |
|---|---|---|---|---|
| (0.70, −0.10, 0.30) | 22.6° | −0.6 cm (contact) | 0.40 rad | 0.168 |
| (0.68, 0.05, 0.30) | 9.3° | 0.8 cm | 0.44 rad | 0.140 |
| (0.66, 0.00, 0.30) | 6.0° | 1.1 cm | 0.46 rad | 0.140 |
| **(0.62, −0.05, 0.30)** | **1.2°** | **1.2 cm** | **0.65 rad** | **0.133** |
| (0.60, 0.00, 0.30) | 0.0° | 1.2 cm | 0.60 rad | 0.111 |

Far from the robot (x ≥ 0.66 m) the wrist cannot keep the gripper vertical, and the tilted hand leaves the
safety ellipsoid (fitted for a vertical gripper). Closer than 0.62 m the manipulability drops. The chosen
placement keeps every trajectory point within 0.77 m of the shoulder (the Panda reaches 0.855 m) and at
least 0.18 m above the floor. A different demonstration needs this placement checked again
(`python panda_scene.py`).

## Results (step 6, all 8 start points)

| Check | Result |
|---|---|
| TCP follows the expected path | ≤ 0.8 mm from the ideal path |
| Joint position limits | ≥ 0.65 rad from every limit |
| Joint velocity limits | never exceeded (uniform scaling) |
| TCP speed | ≤ 1.35 m/s (limit 1.7 m/s) |
| Real gripper ↔ ball | ≥ 1.2 cm |
| Arm links ↔ ball | ≥ 3.8 cm |
| Convergence to x* | ≤ 0.24 mm, in 2.8–6.7 s |
| Clearance: numpy = MuJoCo `mj_geomDistance` | checked on every run (K3) |
