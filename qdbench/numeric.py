"""Independent numerical checker: integrate the equations of motion directly.

This module never uses the closed-form criteria in ``qdbench.families``.
Each family describes its dynamics as a list of ``Segment`` objects (the raw
equations of motion, piecewise in time). We integrate the augmented linear
system  d/dt [x; 1] = [[A(t), f(t)], [0, 0]] [x; 1]  over one period and get the
one-period affine map  x -> M x + eta.  Every state returns iff M = I and eta = 0.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import expm

ArrayFn = Callable[[float], np.ndarray]

# Decision thresholds on the residual max|M_aug^N - I|.
YES_TOL = 1e-7     # below this: closes (numerically)
NO_TOL = 1e-3      # above this: does not close
N_MAX = 12         # largest number of periods checked for the secondary answer


@dataclass
class Segment:
    """Linear dynamics dx/dt = A(t) x + f(t) for a time ``duration``.

    ``A`` and ``f`` are either constant arrays or callables of the time measured
    from the start of the segment. ``pre_jump`` is an optional (dim+1)x(dim+1)
    augmented matrix applied instantaneously at the start of the segment
    (impulsive kicks).
    """

    duration: float
    A: np.ndarray | ArrayFn
    f: Optional[np.ndarray | ArrayFn] = None
    pre_jump: Optional[np.ndarray] = None
    label: str = ""


@dataclass
class NumericResult:
    M_aug: np.ndarray
    residual_1: float
    residuals: list[float] = field(default_factory=list)  # N = 1..N_MAX
    returns_one_period: Optional[bool] = None             # None = ambiguous
    min_return_periods: Optional[int] = None
    ambiguous: bool = False

    def to_dict(self) -> dict:
        return {
            "residual_one_period": self.residual_1,
            "residuals_by_N": self.residuals,
            "returns_one_period": self.returns_one_period,
            "min_return_periods": self.min_return_periods,
            "ambiguous": self.ambiguous,
        }


def _augmented_generator(A, f, dim):
    def gen(t):
        a = A(t) if callable(A) else A
        g = np.zeros((dim + 1, dim + 1))
        g[:dim, :dim] = a
        if f is not None:
            g[:dim, dim] = f(t) if callable(f) else f
        return g
    return gen


def segment_map(seg: Segment, dim: int, rtol: float = 1e-12, atol: float = 1e-14) -> np.ndarray:
    gen = _augmented_generator(seg.A, seg.f, dim)
    constant = not callable(seg.A) and (seg.f is None or not callable(seg.f))
    if constant:
        P = expm(gen(0.0) * seg.duration)
    else:
        n = dim + 1

        def rhs(t, y):
            return (gen(t) @ y.reshape(n, n)).ravel()

        sol = solve_ivp(rhs, (0.0, seg.duration), np.eye(n).ravel(), method="DOP853",
                        rtol=rtol, atol=atol)
        if not sol.success:
            raise RuntimeError(f"integration failed: {sol.message}")
        P = sol.y[:, -1].reshape(n, n)
    if seg.pre_jump is not None:
        P = P @ seg.pre_jump
    return P


def one_period_map(segments: list[Segment], dim: int) -> np.ndarray:
    M = np.eye(dim + 1)
    for seg in segments:
        M = segment_map(seg, dim) @ M
    return M


def analyse(segments: list[Segment], dim: int) -> NumericResult:
    M = one_period_map(segments, dim)
    eye = np.eye(dim + 1)
    residuals = []
    P = eye.copy()
    for _ in range(N_MAX):
        P = M @ P
        residuals.append(float(np.max(np.abs(P - eye))))
    r1 = residuals[0]
    res = NumericResult(M_aug=M, residual_1=r1, residuals=residuals)
    if r1 < YES_TOL:
        res.returns_one_period = True
    elif r1 > NO_TOL:
        res.returns_one_period = False
    else:
        res.ambiguous = True
    for n, r in enumerate(residuals, start=1):
        if r < YES_TOL * n:
            res.min_return_periods = n
            break
        if not (r > NO_TOL):
            res.ambiguous = True
            break
    return res


# Small helpers shared by families -------------------------------------------------

def planar_lorentz_A(omega: float) -> np.ndarray:
    """State (x, y, vx, vy); dv/dt = -i omega v in complex notation v = vx + i vy."""
    return np.array([[0, 0, 1, 0],
                     [0, 0, 0, 1],
                     [0, 0, 0, omega],
                     [0, 0, -omega, 0]], dtype=float)


def faraday_kick(delta_omega: float) -> np.ndarray:
    """Impulse from a sudden change of omega: v -> v - (i/2) delta_omega z (augmented 5x5)."""
    K = np.eye(5)
    # v_x + i v_y -> (v_x + i v_y) - (i/2) d (x + i y)  =>  v_x += (d/2) y,  v_y -= (d/2) x
    K[2, 1] = delta_omega / 2
    K[3, 0] = -delta_omega / 2
    return K


def oscillator_A(kappa: float) -> np.ndarray:
    """State (x, v); dx/dt = v, dv/dt = -kappa x."""
    return np.array([[0, 1], [-kappa, 0]], dtype=float)
