"""
modulation3d.py -- 3D obstacle model and modulation matrix (Step 4, requirements 2.2 and 2.3).

Obstacle (ellipsoid, or sphere when all semi-axes are equal):
    x~       = R^T (x - c)                                   point in the obstacle frame
    Gamma(x) = sum_i ( x~_i / (sf a_i) )^(2p)                 = 1 on the surface, > 1 outside
    n(x)     = R grad~Gamma / ||grad~Gamma||,  grad~Gamma_i = 2p/(sf a_i) (x~_i/(sf a_i))^(2p-1)

Orthonormal basis  E(x) = [n, e1, e2]   (Gram-Schmidt with a helper axis, e2 = n x e1)
Eigenvalues        D(x) = diag(lambda_n, lambda_e, lambda_e)
                   lambda_n = 1 - 1/Gamma^(1/rho),  lambda_e = 1 + 1/Gamma^(1/rho)
Modulation         M(x) = E D E^-1 = E D E^T       (E orthonormal -> E^-1 = E^T)
Modulated DS       x_dot = M(x) f(x)

Notes
* e1, e2 are not unique (any rotation inside the tangent plane is valid), but since both
  tangent directions get the same eigenvalue, M(x) does not depend on that choice:
  M = lambda_n n n^T + lambda_e (I - n n^T). M(x) is therefore continuous.
* On the surface (Gamma = 1): lambda_n = 0, so n^T M f = 0 -> no velocity into the obstacle.
* Far away (Gamma -> inf): D -> I, M -> I, f is unchanged.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def rpy_to_matrix(rpy) -> np.ndarray:
    """Rotation matrix from roll-pitch-yaw [rad] (R = Rz(yaw) Ry(pitch) Rx(roll))."""
    r, p, y = rpy
    Rx = np.array([[1, 0, 0], [0, np.cos(r), -np.sin(r)], [0, np.sin(r), np.cos(r)]])
    Ry = np.array([[np.cos(p), 0, np.sin(p)], [0, 1, 0], [-np.sin(p), 0, np.cos(p)]])
    Rz = np.array([[np.cos(y), -np.sin(y), 0], [np.sin(y), np.cos(y), 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


@dataclass
class Obstacle3D:
    center: np.ndarray                 # c, (3,)
    axes: np.ndarray                   # semi-axes a, (3,)  (equal -> sphere)
    rpy: tuple = (0.0, 0.0, 0.0)       # orientation [rad]
    p: int = 1                         # curvature (1 = ellipsoid; >1 = rounder box-like shape)
    sf: float = 1.0                    # safety factor: the avoided surface is sf * a
    rho: float = 1.0                   # reactivity (>1: reacts from further away)

    def __post_init__(self):
        self.center = np.asarray(self.center, float).reshape(3)
        self.axes = np.asarray(self.axes, float).reshape(3)
        self.R = rpy_to_matrix(self.rpy)

    # ---------------------------------------------------------------- geometry
    def to_local(self, x):
        return self.R.T @ (np.asarray(x, float).reshape(3) - self.center)

    def gamma(self, x) -> float:
        """Distance function Gamma(x) (2.2). Gamma = 1 on the surface, > 1 outside, < 1 inside."""
        a = self.sf * self.axes
        return float(np.sum((self.to_local(x) / a) ** (2 * self.p)))

    def gamma_many(self, X) -> np.ndarray:
        X = np.asarray(X, float).reshape(3, -1)
        Xl = self.R.T @ (X - self.center[:, None])
        return np.sum((Xl / (self.sf * self.axes)[:, None]) ** (2 * self.p), axis=0)

    def grad_gamma(self, x) -> np.ndarray:
        """Analytical gradient of Gamma in the world frame."""
        a = self.sf * self.axes
        xl = self.to_local(x)
        g_local = (2 * self.p / a) * (xl / a) ** (2 * self.p - 1)
        return self.R @ g_local

    def normal(self, x) -> np.ndarray:
        """Unit normal n(x) = grad Gamma / ||grad Gamma|| (2.2)."""
        g = self.grad_gamma(x)
        nrm = np.linalg.norm(g)
        if nrm < 1e-12:                       # exactly at the centre: any direction is valid
            return np.array([1.0, 0.0, 0.0])
        return g / nrm

    # ---------------------------------------------------------------- basis
    @staticmethod
    def tangent_basis(n, helper=None):
        """Orthonormal tangents e1, e2 to n by Gram-Schmidt on a helper axis; e2 = n x e1.
        The helper is the world axis least aligned with n (avoids a degenerate projection)."""
        if helper is None:
            helper = np.eye(3)[np.argmin(np.abs(n))]
        e1 = helper - (helper @ n) * n
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(n, e1)
        return e1, e2

    def basis(self, x, helper=None) -> np.ndarray:
        """E(x) = [n, e1, e2] (columns), orthonormal and right-handed (2.2)."""
        n = self.normal(x)
        e1, e2 = self.tangent_basis(n, helper)
        return np.column_stack([n, e1, e2])

    # ---------------------------------------------------------------- modulation
    def eigenvalues(self, gamma: float):
        """lambda_n (normal) and lambda_e (both tangents). Gamma is clamped to >= 1."""
        g = max(gamma, 1.0)
        inv = 1.0 / g ** (1.0 / self.rho)
        return 1.0 - inv, 1.0 + inv

    def modulation_matrix(self, x, helper=None):
        """M(x) = E D E^-1 (2.3). Returns M, E, D, Gamma."""
        G = self.gamma(x)
        E = self.basis(x, helper)
        ln, le = self.eigenvalues(G)
        D = np.diag([ln, le, le])
        M = E @ D @ E.T                      # E orthonormal: E^-1 = E^T
        return M, E, D, G

    def modulate(self, x, f, repulsion: float = 1.0) -> np.ndarray:
        """x_dot_mod = M(x) f(x)  (2.3).
        Safety (not part of the theory): if numerical integration ever puts x inside
        (Gamma < 1), an extra velocity along n pushes it back out."""
        M, E, _, G = self.modulation_matrix(x)
        xd = M @ np.asarray(f, float).reshape(3)
        if G < 1.0:
            xd = xd + repulsion * (1.0 / max(G, 1e-6) - 1.0) * E[:, 0]
        return xd

    # ---------------------------------------------------------------- plotting
    def surface_mesh(self, n_u: int = 40, n_v: int = 20):
        """Points of the surface Gamma = 1 (for plot_surface)."""
        u = np.linspace(0, 2 * np.pi, n_u)
        v = np.linspace(0, np.pi, n_v)
        a = self.sf * self.axes
        # superellipsoid parametrisation (p = 1: ellipsoid)
        e = 1.0 / self.p
        su = lambda w: np.sign(np.sin(w)) * np.abs(np.sin(w)) ** e
        cu = lambda w: np.sign(np.cos(w)) * np.abs(np.cos(w)) ** e
        P = np.stack([a[0] * np.outer(cu(u), su(v)),
                      a[1] * np.outer(su(u), su(v)),
                      a[2] * np.outer(np.ones_like(u), cu(v))])
        P = np.einsum('ij,jkl->ikl', self.R, P) + self.center[:, None, None]
        return P[0], P[1], P[2]


def make_modulated_ds(f, obstacle: Obstacle3D | None):
    """Return x -> M(x) f(x), for points as columns (3,) or (3, M) like lpv_ds.py."""
    def ds_mod(X):
        X = np.asarray(X, float)
        single = X.ndim == 1
        X = X.reshape(3, -1)
        F = np.asarray(f(X), float).reshape(3, -1)
        if obstacle is None:
            out = F
        else:
            out = np.column_stack([obstacle.modulate(X[:, i], F[:, i]) for i in range(X.shape[1])])
        return out[:, 0] if single else out
    return ds_mod
