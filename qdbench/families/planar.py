"""Charged particle in a uniform, time-dependent magnetic field (planar, 4D phase space).

Three families share this geometry:

* ``lorentz_steps``    - Lorentz-only model (no induced field), piecewise-constant omega(t).
* ``lorentz_sinusoid`` - Lorentz-only model, omega(t) = b + c cos t.

The Lorentz-only model is not a charged particle in a real field, but it is exactly the flow of the
quadratic Hamiltonian H(t) = (1/2) Re[e^{i phi(t)} (p_x + i p_y)^2], with v = e^{-i phi} (p_x - i p_y)
(review by Fable 5.2, adopted 2026-12-18). The problems are posed in (x, v).
* ``maxwell_steps``    - physical field with the induced (Faraday) electric field,
                         piecewise-constant omega(t), impulsive kicks at switches.

Closed-form criteria (Parhizkar and Hafezi, zero-flux
localization draft):

Lorentz-only:  v(t) = v(0) e^{-i phi(t)},  phi(t) = int_0^t omega.
    Every state returns after one period  <=>  phi(T) in 2 pi Z  and  K = int_0^T e^{-i phi} dt = 0.
    If phi(T) = 2 pi p/q with q > 1 the map returns after exactly q periods
    (velocity returns, and the q displacements sum to zero).

Maxwell-consistent:  z = e^{-i phi/2} u,  u'' + (omega^2/4) u = 0, (u, u') continuous at switches.
    M_z = e^{-i Phi/2} M_u, with M_u real 2x2. N-period return <=> e^{-i N Phi/2} M_u^N = I.
"""

from __future__ import annotations

import mpmath as mp
import numpy as np
import sympy as sp

from ..numeric import Segment, faraday_kick, planar_lorentz_A
from .base import N_MAX, ExactResult, Family, S, fmt, is_identity, is_zero, rational_period

I = sp.I


def _steps(p):
    return [(S(s["omega"]), S(s["tau"])) for s in p["steps"]]


def _step_lines(p):
    lines = []
    for k, (w, t) in enumerate(_steps(p), start=1):
        lines.append(f"  {k}. omega = {fmt(w)} for a time {fmt(t)}")
    return "\n".join(lines)


def _period(p):
    return sum(t for _, t in _steps(p))


# --------------------------------------------------------------------------------------
class LorentzSteps(Family):
    name = "lorentz_steps"
    dim = 4
    title = "Lorentz-only model, piecewise-constant"

    def statement(self, p):
        T = _period(p)
        return (
            "A classical particle of unit mass and unit charge moves in the x-y plane under a "
            "spatially uniform field along z. In this model the field acts only through the "
            "Lorentz force: there is no induced electric field. With omega(t) = qB(t)/m the "
            "equations of motion are exactly\n"
            "  dx/dt = v_x,  dy/dt = v_y,  dv_x/dt = omega(t) v_y,  dv_y/dt = -omega(t) v_x.\n"
            "Within one drive period omega(t) is piecewise constant:\n"
            f"{_step_lines(p)}\n"
            f"after which the sequence repeats, so the drive period is T = {fmt(T)}."
        )

    def exact(self, p):
        phi = sp.Integer(0)
        K = sp.Integer(0)
        for w, t in _steps(p):
            if w == 0:
                K += t * sp.exp(-I * phi)
            else:
                K += sp.exp(-I * phi) * (1 - sp.exp(-I * w * t)) / (I * w)
            phi += w * t
        r = sp.nsimplify(phi / (2 * sp.pi))
        q = rational_period(r)
        K_zero = is_zero(K)
        if q == 1:
            if K_zero:
                return ExactResult(True, 1, "phi(T) in 2*pi*Z and K = 0")
            return ExactResult(False, None,
                               f"phi(T) in 2*pi*Z but |K| = {float(abs(sp.N(K, 30))):.6g} != 0: "
                               "uniform drift every period")
        if q is not None and q <= N_MAX:
            return ExactResult(False, q, f"phi(T) = 2*pi*{r}: velocity returns only after {q} periods, "
                                         "and then the displacements cancel")
        return ExactResult(False, None, f"phi(T) = 2*pi*{r}: no return within {N_MAX} periods")

    def segments(self, p):
        return [Segment(float(t), planar_lorentz_A(float(w)), label=f"omega={w}") for w, t in _steps(p)]


# --------------------------------------------------------------------------------------
class LorentzSinusoid(Family):
    """omega(t) = b + c cos(t + t0)  (drive frequency 1, period 2 pi).

    c is either an exact rational/number or a Bessel zero given as {"bessel_zero": [n, k]}
    (the k-th positive zero j_{n,k} of J_n).
    Criterion: b integer and J_b(c) = 0. Uses Bourget's hypothesis (Siegel): J_n and J_m
    (integers n != m >= 0) share no positive zero; Siegel: J_n(x) != 0 for algebraic x != 0.
    """

    name = "lorentz_sinusoid"
    dim = 4
    title = "Lorentz-only model, sinusoidal with bias"

    @staticmethod
    def _c_text(c):
        if isinstance(c, dict):
            n, k = c["bessel_zero"]
            approx = mp.besseljzero(n, k)
            ordinal = {1: "first", 2: "second", 3: "third"}[k]
            return f"c = j_{{{n},{k}}} ~ {mp.nstr(approx, 8)}, the {ordinal} positive zero of the Bessel function J_{n}"
        return f"c = {fmt(c)}"

    @staticmethod
    def _c_value(c):
        if isinstance(c, dict):
            n, k = c["bessel_zero"]
            return float(mp.besseljzero(n, k))
        return float(S(c))

    def statement(self, p):
        shift = p.get("phase", "cos")
        drive = "b + c cos(t)" if shift == "cos" else "b + c sin(t)"
        return (
            "A classical particle of unit mass and unit charge moves in the x-y plane under a "
            "spatially uniform field along z. In this model the field acts only through the "
            "Lorentz force: there is no induced electric field. With omega(t) = qB(t)/m the "
            "equations of motion are exactly\n"
            "  dx/dt = v_x,  dy/dt = v_y,  dv_x/dt = omega(t) v_y,  dv_y/dt = -omega(t) v_x,\n"
            f"with omega(t) = {drive}, so the drive period is T = 2π. The parameters are\n"
            f"  b = {fmt(p['b'])},  {self._c_text(p['c'])}."
        )

    def exact(self, p):
        b = sp.nsimplify(S(p["b"]))
        c = p["c"]
        q = rational_period(b)
        if q is None:
            return ExactResult(False, None, "b irrational: phi(T) not a rational multiple of 2*pi")
        if q > 1:
            return (ExactResult(False, q, f"phi(T) = 2*pi*{b}: returns after {q} periods")
                    if q <= N_MAX else ExactResult(False, None, f"phi(T) = 2*pi*{b}"))
        n = abs(int(b))
        # K = 2*pi*(-1)^b J_b(c) (up to a unit phase for the sin variant)
        if isinstance(c, dict):
            m, k = c["bessel_zero"]
            if m == n:
                return ExactResult(True, 1, f"b = {b} integer and c = j_{{{m},{k}}} is a zero of J_{n}: K = 0")
            return ExactResult(False, None, f"K = 2*pi*J_{n}(j_{{{m},{k}}}) != 0 (Bourget/Siegel): drift")
        cv = S(c)
        if cv != 0 and cv.is_algebraic:
            return ExactResult(False, None, f"K = 2*pi*J_{n}({cv}) != 0 (zeros of J_n are transcendental): drift")
        raise ValueError("cannot decide exactly for this c")

    def segments(self, p):
        b = float(S(p["b"]))
        c = self._c_value(p["c"])
        trig = np.cos if p.get("phase", "cos") == "cos" else np.sin
        A = lambda t: planar_lorentz_A(b + c * trig(t))  # noqa: E731
        return [Segment(2 * np.pi, A, label="sinusoid")]


# --------------------------------------------------------------------------------------
class MaxwellSteps(Family):
    name = "maxwell_steps"
    dim = 4
    title = "Physical magnetic field with Faraday kicks, piecewise-constant"

    def statement(self, p):
        steps = _steps(p)
        T = _period(p)
        switch_at_0 = steps[-1][0] != steps[0][0]
        boundary = (
            "Compare the state (x, y, v_x, v_y) immediately after the switch at t = 0 with the state "
            "immediately after the switch at t = T, so that every switch in the cycle is counted once."
            if switch_at_0 else
            "omega(t) does not jump at t = 0 or t = T, so compare the states at t = 0 and t = T."
        )
        return (
            "A classical particle of unit mass and unit charge moves in the x-y plane in a spatially "
            "uniform, time-dependent magnetic field B(t) along z. The field is a real magnetic field, "
            "so it induces an electric field: the azimuthal field about the origin (solenoid geometry), "
            "E = -(1/2) (dB/dt) (-y, x). With z = x + i y and omega(t) = qB(t)/m the equation of "
            "motion is\n"
            "  z'' + i omega(t) z' + (i/2) omega'(t) z = 0.\n"
            "Within one drive period omega(t) is piecewise constant and switches instantaneously "
            "(each switch gives the impulsive kick implied by the equation above):\n"
            f"{_step_lines(p)}\n"
            f"after which the sequence repeats, so the drive period is T = {fmt(T)}. {boundary}"
        )

    def exact(self, p):
        steps = _steps(p)
        Mu = sp.eye(2)
        Phi = sp.Integer(0)
        for w, t in steps:
            Om = sp.Abs(w) / 2
            if Om == 0:
                R = sp.Matrix([[1, t], [0, 1]])
            else:
                R = sp.Matrix([[sp.cos(Om * t), sp.sin(Om * t) / Om],
                               [-Om * sp.sin(Om * t), sp.cos(Om * t)]])
            Mu = R * Mu
            Phi += w * t
        phase = sp.exp(-I * Phi / 2)
        P = sp.eye(2)
        for n in range(1, N_MAX + 1):
            P = sp.simplify(P * Mu)
            if is_identity(sp.simplify(phase ** n * P)):
                if n == 1:
                    return ExactResult(True, 1, f"Phi/2 = {sp.nsimplify(Phi/2)}, M_u = e^(i Phi/2) I")
                return ExactResult(False, n, f"first N with e^(-i N Phi/2) M_u^N = I is N = {n}")
        return ExactResult(False, None, f"e^(-i N Phi/2) M_u^N != I for N <= {N_MAX} "
                                        f"(tr M_u = {sp.nsimplify(sp.simplify(Mu.trace()))}, Phi = {sp.nsimplify(Phi)})")

    def segments(self, p):
        steps = [(float(w), float(t)) for w, t in _steps(p)]
        segs = []
        for k, (w, t) in enumerate(steps):
            w_prev = steps[k - 1][0]  # k = 0 -> last step: switch at t = 0 (= switch at t = T)
            kick = faraday_kick(w - w_prev) if w != w_prev else None
            segs.append(Segment(t, planar_lorentz_A(w), pre_jump=kick, label=f"omega={w}"))
        return segs
