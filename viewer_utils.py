"""
viewer_utils.py -- smooth real-time viewing in the MuJoCo viewer.

RateLimiter     precise frame pacing (Windows' default sleep resolution is ~15.6 ms, which turns
                time.sleep(1/60) into ~30 fps). Uses a 1 ms system timer + perf_counter.
FpsMeter        prints the real frame rate of the viewer every few seconds.
free_camera     a camera looking at a given point
"""
import sys
import time

import mujoco
import numpy as np


def _high_res_timer(enable=True):
    """On Windows, ask for 1 ms timer resolution (restored with enable=False)."""
    if sys.platform.startswith('win'):
        try:
            import ctypes
            (ctypes.windll.winmm.timeBeginPeriod if enable else ctypes.windll.winmm.timeEndPeriod)(1)
        except Exception:
            pass


class RateLimiter:
    def __init__(self, hz=60.0):
        self.period = 1.0 / hz
        _high_res_timer(True)
        self.next = time.perf_counter()

    def sleep(self):
        self.next += self.period
        remaining = self.next - time.perf_counter()
        if remaining > 0:
            if remaining > 0.002:
                time.sleep(remaining - 0.0015)       # coarse sleep ...
            while time.perf_counter() < self.next:   # ... then a short precise wait
                pass
        else:                                         # rendering is slower than the target:
            self.next = time.perf_counter()           # don't try to catch up (no stutter bursts)

    def close(self):
        _high_res_timer(False)


class FpsMeter:
    def __init__(self, every=3.0, label='viewer'):
        self.every, self.label = every, label
        self.t0, self.n = time.perf_counter(), 0

    def tick(self):
        self.n += 1
        dt = time.perf_counter() - self.t0
        if dt >= self.every:
            print(f'  [{self.label}] {self.n / dt:.0f} fps')
            self.t0, self.n = time.perf_counter(), 0


def free_camera(lookat, distance=1.4, azimuth=200, elevation=-25):
    cam = mujoco.MjvCamera()
    cam.lookat[:] = np.asarray(lookat, float)
    cam.distance, cam.azimuth, cam.elevation = distance, azimuth, elevation
    return cam
