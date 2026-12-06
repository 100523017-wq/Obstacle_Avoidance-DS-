"""
ds3d.py -- 3D autonomous DS (Step 4, requirement 2.1).

Two ways to get an LPV-DS in R^3:

1) lift_lpvds_to_3d(ds2d, z_star, alpha)  [default]
   Your Exercise 1 DS learned in 2D plus a stable z-dynamics for every local system:
       A_k^3D = [[A_k, 0], [0, -alpha]],   b_k^3D = -A_k^3D x*,   gamma_k(x) = gamma_k(x, y)
   => f_3D(x, y, z) = [ f_2D(x, y) ;  -alpha (z - z*) ]
   It is still an LPV-DS, so the same Lyapunov argument applies with P_3D = blkdiag(P, p_z).

2) LPVDS.from_mat('...3D model.mat')  -- a DS learned directly in 3D in MATLAB
   (e.g. ds-opt/models/3D-Sink/3D-Sink_pqlf_1.mat). lpv_ds.py works in any dimension.

Stability (analytical): with V(x) = (x - x*)^T P (x - x*),
    V_dot = sum_k gamma_k(x) (x - x*)^T (A_k^T P + P A_k) (x - x*) < 0   for x != x*
whenever P > 0, A_k^T P + P A_k < 0 for all k and b_k = -A_k x*  (gamma_k >= 0, sum = 1).
=> x* is globally asymptotically stable.  find_common_lyapunov_P() computes such a P.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

from lpv_ds import GMM, LPVDS


class LiftedLPVDS:
    """3D DS from a 2D LPV-DS: planar part = learned DS, z part = -alpha (z - z*)."""

    def __init__(self, ds2d: LPVDS, z_star: float = 0.0, alpha: float = 2.0, P2d: np.ndarray | None = None):
        assert ds2d.dim == 2
        self.ds2d = ds2d
        self.alpha = float(alpha)
        self.att = np.r_[ds2d.att, z_star]
        K = ds2d.gmm.K
        # Equivalent 3D LPV-DS parameters (used for the stability certificate)
        self.A_k = np.zeros((3, 3, K))
        self.A_k[:2, :2, :] = ds2d.A_k
        self.A_k[2, 2, :] = -self.alpha
        self.b_k = np.zeros((3, K))
        self.b_k[:2, :] = ds2d.b_k                 # keep the learned b_k (xy = your DS exactly)
        self.b_k[2, :] = self.alpha * z_star       # z-part: -alpha z + alpha z*
        P2d = ds2d.P if P2d is None else P2d
        self.P = np.zeros((3, 3)); self.P[:2, :2] = P2d; self.P[2, 2] = np.trace(P2d) / 2
        self.dim = 3

    def __call__(self, x):
        x = np.asarray(x, float)
        single = x.ndim == 1
        X = x.reshape(3, -1)
        # gamma_k depends on (x, y) only -> evaluate the 3D LPV-DS
        beta = self._posteriors(X[:2])
        f_k = np.einsum('ijk,jm->ikm', self.A_k, X) + self.b_k[:, :, None]
        Xd = np.einsum('km,ikm->im', beta, f_k)
        return Xd[:, 0] if single else Xd

    def _posteriors(self, Xy):
        from lpv_ds import posterior_probs_gmm
        return posterior_probs_gmm(Xy, self.ds2d.gmm)

    def check_stability_conditions(self, P=None):
        return stability_conditions(self.A_k, self.b_k, self.att, self.P if P is None else P)


def stability_conditions(A_k, b_k, att, P):
    """max eigenvalue of A_k^T P + P A_k for every k, P > 0, and the b_k = -A_k x* residual."""
    K = A_k.shape[2]
    lam = np.array([np.linalg.eigvalsh(A_k[:, :, k].T @ P + P @ A_k[:, :, k]).max() for k in range(K)])
    b_res = max(np.abs(b_k[:, k] + A_k[:, :, k] @ att).max() for k in range(K))
    return dict(max_eig_per_k=lam, all_negative_definite=bool(np.all(lam < 0)),
                P_positive_definite=bool(np.linalg.eigvalsh(P).min() > 0), max_b_residual=float(b_res))


def find_common_lyapunov_P(A_k: np.ndarray, n_restarts: int = 40, seed: int = 0):
    """Search P > 0 (trace 1) minimising max_k lambda_max(A_k^T P + P A_k).
    A negative optimum is a certificate of global asymptotic stability (same conditions as the
    P-QLF constraint used when learning the LPV-DS in MATLAB). Returns (P, worst eigenvalue)."""
    d = A_k.shape[0]
    il = np.tril_indices(d)
    diag = np.where(il[0] == il[1])[0]

    def P_of(t):
        L = np.zeros((d, d)); vals = t.copy(); vals[diag] = np.exp(vals[diag]); L[il] = vals
        P = L @ L.T
        return P / np.trace(P)

    def worst(t):
        P = P_of(t)
        return max(np.linalg.eigvalsh(A_k[:, :, k].T @ P + P @ A_k[:, :, k]).max() for k in range(A_k.shape[2]))

    rng = np.random.default_rng(seed)
    best = None
    for s in [np.zeros(len(il[0]))] + list(rng.normal(size=(n_restarts, len(il[0]))) * 2):
        r = minimize(worst, s, method='Nelder-Mead', options=dict(xatol=1e-12, fatol=1e-14, maxiter=20000))
        if best is None or r.fun < best.fun:
            best = r
    return P_of(best.x), float(best.fun)
