"""One-dimensional driven quadratic systems  x'' + kappa(t) x = F(t)  (2D phase space).

* ``breathing_trap``  - smooth electric gradient built from a breathing envelope
                        (Ermakov construction):  kappa = W^2/rho^4 - rho''/rho,
                        rho = 1 + eps cos(m t), T = 2 pi.
                        Solutions rho e^{+-i Theta}, Theta' = W/rho^2, rho periodic, so
                        M = F R(Theta_T) F^{-1} with Theta_T = 2 pi W / (1 - eps^2)^{3/2}.
                        nu = Theta_T / 2 pi:  one-period return <=> nu in Z;
                        nu = p/q  ->  first return after q periods.
* ``piecewise_trap``  - piecewise-constant kappa (positive, zero or negative) with an
                        optional piecewise-constant uniform force F: exact product of
                        affine 2x2 maps (SymPy).
"""

from __future__ import annotations

import numpy as np
import sympy as sp

from ..numeric import Segment, oscillator_A
from .base import N_MAX, ExactResult, Family, S, fmt, is_identity, rational_period


# --------------------------------------------------------------------------------------
class BreathingTrap(Family):
    name = "breathing_trap"
    dim = 2
    title = "Smooth breathing electric trap (Ermakov family)"

    @staticmethod
    def _params(p):
        return S(p["W"]), S(p["eps"]), int(p["m"])

    def statement(self, p):
        W, eps, m = self._params(p)
        mt = "t" if m == 1 else f"{m}t"
        m2 = "" if m == 1 else f"{m*m} "
        return (
            "A classical particle of unit mass moves on a line in a time-dependent harmonic potential, "
            "x'' + kappa(t) x = 0, with\n"
            f"  kappa(t) = W^2 / (1 + eps cos({mt}))^4 + {m2}eps cos({mt}) / (1 + eps cos({mt})),\n"
            f"where W = {fmt(W)} and eps = {fmt(eps)}. The drive period is T = 2π."
        )

    def exact(self, p):
        W, eps, m = self._params(p)
        nu = sp.nsimplify(sp.simplify(W / (1 - eps ** 2) ** sp.Rational(3, 2)))
        q = rational_period(nu)
        if q == 1:
            return ExactResult(True, 1, f"Theta(T)/2pi = W/(1-eps^2)^(3/2) = {nu} is an integer")
        if q is not None and q <= N_MAX:
            extra = " (M = -I)" if q == 2 else ""
            return ExactResult(False, q, f"Theta(T)/2pi = {nu}: first return after {q} periods{extra}")
        return ExactResult(False, None, f"Theta(T)/2pi = {nu}: no return within {N_MAX} periods")

    def segments(self, p):
        W, eps, m = (float(x) for x in self._params(p))
        m = int(m)

        def A(t):
            c = np.cos(m * t)
            kappa = W ** 2 / (1 + eps * c) ** 4 + m * m * eps * c / (1 + eps * c)
            return oscillator_A(kappa)

        return [Segment(2 * np.pi, A, label="breathing")]


# --------------------------------------------------------------------------------------
class PiecewiseTrap(Family):
    name = "piecewise_trap"
    dim = 2
    title = "Piecewise-constant trap (focusing, free, defocusing) with optional uniform force"

    @staticmethod
    def _steps(p):
        return [(S(s["kappa"]), S(s["tau"]), S(s.get("F", 0))) for s in p["steps"]]

    def statement(self, p):
        steps = self._steps(p)
        T = sum(t for _, t, _ in steps)
        forced = any(F != 0 for _, _, F in steps)
        lines = []
        for k, (ka, t, F) in enumerate(steps, start=1):
            force = f", F = {fmt(F)}" if forced else ""
            lines.append(f"  {k}. kappa = {fmt(ka)}{force} for a time {fmt(t)}")
        eom = "x'' = -kappa(t) x + F(t)" if forced else "x'' = -kappa(t) x"
        what = "a spring constant kappa(t) and a uniform force F(t) that are" if forced else \
               "a spring constant kappa(t) that is"
        return (
            f"A classical particle of unit mass moves on a line, {eom}, with {what} piecewise constant "
            "within one drive period (negative kappa means an inverted, repulsive potential):\n"
            + "\n".join(lines)
            + f"\nafter which the sequence repeats, so the drive period is T = {fmt(T)}."
        )

    def one_period_exact(self, p) -> sp.Matrix:
        """Exact augmented 3x3 map acting on (x, v, 1)."""
        M = sp.eye(3)
        for ka, t, F in self._steps(p):
            if ka == 0:
                R = sp.Matrix([[1, t], [0, 1]])
                eta = sp.Matrix([F * t ** 2 / 2, F * t])
            else:
                if ka > 0:
                    w = sp.sqrt(ka)
                    R = sp.Matrix([[sp.cos(w * t), sp.sin(w * t) / w], [-w * sp.sin(w * t), sp.cos(w * t)]])
                else:
                    lam = sp.sqrt(-ka)
                    R = sp.Matrix([[sp.cosh(lam * t), sp.sinh(lam * t) / lam],
                                   [lam * sp.sinh(lam * t), sp.cosh(lam * t)]])
                R = R.applyfunc(lambda e: sp.simplify(e.rewrite(sp.exp)))
                xstar = sp.Matrix([F / ka, 0])           # shifted equilibrium
                eta = (sp.eye(2) - R) * xstar
            A = sp.eye(3)
            A[:2, :2] = R
            A[:2, 2] = eta
            M = sp.simplify(A * M)
        return M

    def exact(self, p):
        M = self.one_period_exact(p)
        P = sp.eye(3)
        for n in range(1, N_MAX + 1):
            P = sp.simplify(M * P)
            if is_identity(P):
                if n == 1:
                    return ExactResult(True, 1, "exact product of step maps is the identity (M = I, eta = 0)")
                return ExactResult(False, n, f"first exact return after N = {n} periods")
        R = M[:2, :2]
        tr = sp.nsimplify(sp.simplify(R.trace()))
        lin = "M = I but eta != 0 (rigid translation)" if is_identity(R) else f"tr M = {tr}"
        return ExactResult(False, None, f"no return within {N_MAX} periods; {lin}")

    def segments(self, p):
        segs = []
        for ka, t, F in self._steps(p):
            f = None if F == 0 else np.array([0.0, float(F)])
            segs.append(Segment(float(t), oscillator_A(float(ka)), f=f, label=f"kappa={ka}"))
        return segs
