"""
lpv_ds.py -- Python port of the LPV-DS (Linear Parameter Varying Dynamical System)
from Exercise 1 (exercise1_learning / ds-opt, Figueroa & Billard, CoRL 2018).

    x_dot = f(x) = sum_k gamma_k(x) * (A_k x + b_k)

where gamma_k(x) are the normalized GMM posterior probabilities p(k | x).

Conventions follow the MATLAB code so results can be compared one-to-one:
  * points are COLUMNS: x has shape (d,) for one point or (d, M) for M points
  * A_k has shape (d, d, K), b_k has shape (d, K)
  * gmm.Mu (d, K), gmm.Sigma (d, d, K), gmm.Priors (K,)

Ported MATLAB files:
  ml_gaussPDF.m             -> gauss_pdf
  posterior_probs_gmm.m     -> posterior_probs_gmm
  lpv_ds.m                  -> lpv_ds / LPVDS.__call__
  Simulation.m (no obst.)   -> simulate
  lyapunov_function_PQLF.m  -> lyapunov_function_pqlf
  lyapunov_derivative_PQLF.m-> lyapunov_derivative_pqlf
  plot_ds_model.m           -> plot_ds_model (matplotlib streamplot)
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

REALMIN = np.finfo(float).tiny  # MATLAB realmin
EPS = np.finfo(float).eps       # MATLAB eps


# --------------------------------------------------------------------------
# GMM helpers
# --------------------------------------------------------------------------
@dataclass
class GMM:
    Priors: np.ndarray  # (K,)
    Mu: np.ndarray      # (d, K)
    Sigma: np.ndarray   # (d, d, K)

    def __post_init__(self):
        self.Priors = np.atleast_1d(np.asarray(self.Priors, float)).ravel()
        K = self.Priors.size
        self.Mu = np.asarray(self.Mu, float).reshape(-1, K)
        d = self.Mu.shape[0]
        self.Sigma = np.asarray(self.Sigma, float).reshape(d, d, K)

    @property
    def K(self) -> int:
        return self.Priors.size


def gauss_pdf(X: np.ndarray, mu: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    """Port of ml_gaussPDF.m. X: (d, N); returns (N,)."""
    X = np.atleast_2d(X)
    d = X.shape[0]
    D = (X - mu.reshape(d, 1)).T                       # (N, d)
    q = np.sum((D @ np.linalg.inv(sigma)) * D, axis=1)
    return np.exp(-0.5 * q) / np.sqrt((2 * np.pi) ** d * (abs(np.linalg.det(sigma)) + REALMIN)) + REALMIN


def posterior_probs_gmm(X: np.ndarray, gmm: GMM, normalize: bool = True) -> np.ndarray:
    """Port of posterior_probs_gmm.m. X: (d, M); returns (K, M)."""
    X = np.atleast_2d(X)
    Px_k = np.stack([gauss_pdf(X, gmm.Mu[:, k], gmm.Sigma[:, :, k]) + EPS for k in range(gmm.K)])
    alpha = gmm.Priors[:, None] * Px_k
    return alpha / alpha.sum(axis=0, keepdims=True) if normalize else alpha


# --------------------------------------------------------------------------
# The dynamical system
# --------------------------------------------------------------------------
def lpv_ds(x: np.ndarray, gmm: GMM, A_k: np.ndarray, b_k: np.ndarray) -> np.ndarray:
    """Port of lpv_ds.m. x: (d,) or (d, M); returns same shape."""
    x = np.asarray(x, float)
    single = x.ndim == 1
    X = x.reshape(-1, 1) if single else x
    if A_k.ndim == 2:                                   # plain linear DS: A x + b
        Xd = A_k @ X + b_k.reshape(-1, 1)
    else:
        beta = posterior_probs_gmm(X, gmm)              # (K, M)
        # local dynamics f_k(x) = A_k x + b_k  ->  (d, K, M)
        f_k = np.einsum('ijk,jm->ikm', A_k, X) + b_k[:, :, None]
        Xd = np.einsum('km,ikm->im', beta, f_k)
    return Xd[:, 0] if single else Xd


@dataclass
class LPVDS:
    """Callable LPV-DS: ds(x) -> x_dot. Mirrors the MATLAB handle @(x) lpv_ds(x, ds_gmm, A_k, b_k)."""
    gmm: GMM
    A_k: np.ndarray            # (d, d, K)
    b_k: np.ndarray            # (d, K)
    att: np.ndarray            # (d,)
    P: np.ndarray | None = None  # Lyapunov matrix (I for QLF, P_est for P-QLF)
    name: str = ''
    x0_all: np.ndarray | None = field(default=None, repr=False)   # start points (columns)
    Data: np.ndarray | None = field(default=None, repr=False)     # demonstrations [x; x_dot]
    limits: np.ndarray | None = field(default=None, repr=False)   # [xmin xmax ymin ymax] (GUI)

    def __post_init__(self):
        K = self.gmm.K
        self.att = np.asarray(self.att, float).ravel()
        d = self.att.size
        self.A_k = np.asarray(self.A_k, float).reshape(d, d, K)
        self.b_k = np.asarray(self.b_k, float).reshape(d, K)
        if self.P is None:
            self.P = np.eye(d)

    @property
    def dim(self) -> int:
        return self.att.size

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return lpv_ds(x, self.gmm, self.A_k, self.b_k)

    # ---- loading -------------------------------------------------------
    @classmethod
    def from_mat(cls, path: str) -> 'LPVDS':
        """Load a model saved by save_lpvDS_to_Mat.m or by export_lpvds_for_python.m."""
        from scipy.io import loadmat
        m = loadmat(path, squeeze_me=True, struct_as_record=False)
        g = m['ds_gmm']
        gmm = GMM(Priors=g.Priors, Mu=g.Mu, Sigma=g.Sigma)
        P = m.get('P_est', m.get('P_opt'))
        d = np.size(m['att'])

        def opt(*keys):  # first non-empty field among keys
            for k in keys:
                if k in m and np.size(m[k]) > 0:
                    return np.asarray(m[k], float)
            return None
        x0 = opt('x0_all', 'x0_sim')
        Data = opt('Data')
        return cls(gmm=gmm, A_k=m['A_k'], b_k=m['b_k'], att=m['att'],
                   P=None if P is None or np.size(P) == 0 else np.atleast_2d(P),
                   name=str(m.get('name', '')),
                   x0_all=None if x0 is None else x0.reshape(d, -1),
                   Data=None if Data is None else Data.reshape(2 * d, -1),
                   limits=opt('limits'))

    # ---- stability diagnostics ----------------------------------------
    def check_stability_conditions(self, P: np.ndarray | None = None) -> dict:
        """Sufficient GAS conditions from the LPV-DS paper:
            QLF  : A_k^T + A_k < 0               (P = I)
            P-QLF: A_k^T P + P A_k < 0
            and  b_k = -A_k x*  (all local DS share the attractor)
        Returns max eigenvalue per k and max |b_k + A_k x*|."""
        P = self.P if P is None else P
        max_eigs, b_err = [], []
        for k in range(self.gmm.K):
            A = self.A_k[:, :, k]
            S = A.T @ P + P @ A
            max_eigs.append(np.linalg.eigvalsh(0.5 * (S + S.T)).max())
            b_err.append(np.abs(self.b_k[:, k] + A @ self.att).max())
        return {'max_eig_per_k': np.array(max_eigs), 'all_negative_definite': bool(np.all(np.array(max_eigs) < 0)),
                'max_b_residual': float(np.max(b_err))}


def linear_ds(A: np.ndarray, att: np.ndarray):
    """Simple globally stable linear DS x_dot = A (x - x*) (A Hurwitz)."""
    att = np.asarray(att, float).ravel()

    def f(x):
        x = np.asarray(x, float)
        return A @ (x - att) if x.ndim == 1 else A @ (x - att[:, None])
    return f


# --------------------------------------------------------------------------
# Lyapunov functions (ports of lyap-plotting/*.m)
# --------------------------------------------------------------------------
def lyapunov_function_pqlf(X: np.ndarray, att: np.ndarray, P: np.ndarray) -> np.ndarray:
    """V(x) = (x - x*)^T P (x - x*). X: (d, M) -> (M,)"""
    E = np.atleast_2d(X) - np.asarray(att).reshape(-1, 1)
    return np.einsum('im,ij,jm->m', E, P, E)


def lyapunov_derivative_pqlf(X: np.ndarray, att: np.ndarray, P: np.ndarray, ds) -> np.ndarray:
    """dV/dt = f(x)^T (P + P^T)(x - x*). X: (d, M) -> (M,)"""
    X = np.atleast_2d(X)
    E = X - np.asarray(att).reshape(-1, 1)
    return np.einsum('im,im->m', ds(X), (P + P.T) @ E)


# --------------------------------------------------------------------------
# Simulation (port of Simulation.m without obstacles/perturbations)
# --------------------------------------------------------------------------
def simulate(x0: np.ndarray, ds, dt: float = 0.01, i_max: int = 10000, tol: float = 0.005,
             xT: np.ndarray | None = None):
    """Forward-Euler integration, identical to Simulation.m:
        x_{i+1} = x_i + f(x_i - xT) dt
    stops when |x_dot| < tol on the last 4 steps for ALL trajectories, or i > i_max - 2.

    x0: (d, nb) start points (columns). Returns x (d, T, nb), xd (d, T, nb), t (T,).
    """
    x0 = np.asarray(x0, float)
    if x0.ndim == 1:
        x0 = x0.reshape(-1, 1)
    d, nb = x0.shape
    XT = np.zeros((d, 1)) if xT is None else np.asarray(xT, float).reshape(d, 1)

    xs, xds = [x0.copy()], []
    i = 1
    while True:
        xd = ds(xs[-1] - XT).reshape(d, nb)
        xds.append(xd)
        xs.append(xs[-1] + xd * dt)
        if i > 3 and (np.all(np.abs(np.stack(xds[-4:])) < tol) or i > i_max - 2):
            xs.pop()  # MATLAB removes the last (un-differentiated) sample
            break
        i += 1
    x = np.stack(xs, axis=1)
    xd = np.stack(xds, axis=1)
    t = np.arange(x.shape[1]) * dt
    return x, xd, t


# --------------------------------------------------------------------------
# Plotting
# --------------------------------------------------------------------------
def eval_grid(ds, limits, n: int = 200, target=(0.0, 0.0)):
    """Evaluate ds on an n x n meshgrid (same as plot_ds_model.m, x_ = x - target)."""
    xs = np.linspace(limits[0], limits[1], n)
    ys = np.linspace(limits[2], limits[3], n)
    Xg, Yg = np.meshgrid(xs, ys)
    pts = np.vstack([Xg.ravel(order='F'), Yg.ravel(order='F')])   # MATLAB x(:) order
    V = ds(pts - np.asarray(target, float).reshape(2, 1))
    U = V[0].reshape(Xg.shape, order='F')
    W = V[1].reshape(Xg.shape, order='F')
    return Xg, Yg, U, W


def plot_ds_model(ax, ds, limits, n: int = 200, density: float = 1.6, color='tab:blue', **kw):
    """2D streamlines of the DS (matplotlib equivalent of streamslice)."""
    Xg, Yg, U, W = eval_grid(ds, limits, n)
    h = ax.streamplot(Xg, Yg, U, W, density=density, color=color, linewidth=0.75, arrowsize=0.8, **kw)
    ax.set_xlim(limits[0], limits[1]); ax.set_ylim(limits[2], limits[3])
    ax.set_xlabel('$x_1$'); ax.set_ylabel('$x_2$')
    return h
