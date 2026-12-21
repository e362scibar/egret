# python/rigor_util.py
#
# Copyright (C) 2026 Hirokazu Maesaka (RIKEN SPring-8 Center)
#
# This file is part of Egret: Engine for General Research in
# Energetic-beam Tracking.
#
# Egret is free software: you can redistribute it and/or modify it
# under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

"""Exact-Hamiltonian (canonical_rigor) building blocks and integrators in canonical 6D coordinates.

With P = sqrt(1 + 2 delta + beta0^2 delta^2 - px^2 - py^2) the Hamiltonian is
    H = delta - (1 + h x) P + h x + h^2 x^2 / 2 + V(x, y),
where h is the curvature and V the potential of the transverse field. The force F = -grad V is given per unit length.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Final

import numpy as np
import numpy.typing as npt

from .drift_util import IDX_DELTA, IDX_PX, IDX_PY, IDX_X, IDX_Y, IDX_Z, STATE_DIM
from .fixed_delta_util import fixed_delta_drift_jacobian, fixed_delta_drift_map, fixed_delta_rhs

TWO: Final[float] = 2.0
HALF: Final[float] = 0.5
RK4_OUTER_WEIGHT: Final[float] = 1.0 / 6.0
RK4_INNER_WEIGHT: Final[float] = 2.0 / 6.0
YOSHIDA_EXPONENT: Final[float] = 1.0 / 3.0
BEND_VARS: Final[int] = 4
BEND_X, BEND_PX, BEND_PY, BEND_DELTA = range(BEND_VARS)
# Below this total kick |F| L [rad] the steering map uses the symplectic drift-kick-drift composition (error of order
# (|F| L)^2), because the closed form divides by |F|
STEERING_SMALL_KICK: Final[float] = 1.0e-8


@dataclass(frozen=True)
class RigorForce:
    """Transverse force F = -grad V per unit length at a point and its gradient dF_i / dx_j."""

    fx: float = 0.0
    fy: float = 0.0
    gxx: float = 0.0
    gxy: float = 0.0
    gyy: float = 0.0


ZERO_FORCE: Final[RigorForce] = RigorForce()
FieldFunction = Callable[[float, float], RigorForce]


def step_count(length: float, ds: float) -> int:
    """Number of equal steps used to cover an element of the given length (0 for a zero-length element)."""
    abs_len = abs(length)
    if abs_len == 0.0:
        return 0
    return int(math.ceil(abs_len / abs(ds)))


def _longitudinal_momentum(vec: npt.NDArray[np.floating], beta0_sq: float) -> float:
    """P = sqrt(1 + 2 delta + beta0^2 delta^2 - px^2 - py^2); NaN if the argument is not positive."""
    delta = vec[IDX_DELTA]
    arg = 1.0 + TWO * delta + beta0_sq * delta * delta - vec[IDX_PX] ** 2 - vec[IDX_PY] ** 2
    return math.sqrt(arg) if arg > 0.0 else math.nan


def rigor_drift_map(vec: npt.NDArray[np.floating], length: float, beta0_sq: float) -> npt.NDArray[np.floating]:
    """Exact map of the drift Hamiltonian H = delta - P."""
    p_long = _longitudinal_momentum(vec, beta0_sq)
    out = np.array(vec, dtype=float)
    out[IDX_X] += length * vec[IDX_PX] / p_long
    out[IDX_Y] += length * vec[IDX_PY] / p_long
    out[IDX_Z] += length * (1.0 - (1.0 + beta0_sq * vec[IDX_DELTA]) / p_long)
    return out


def rigor_drift_jacobian(vec: npt.NDArray[np.floating], length: float, beta0_sq: float) -> npt.NDArray[np.floating]:
    """Jacobian of rigor_drift_map at the given vector."""
    px, py, delta = vec[IDX_PX], vec[IDX_PY], vec[IDX_DELTA]
    c = 1.0 + beta0_sq * delta
    inv_p = 1.0 / _longitudinal_momentum(vec, beta0_sq)
    inv_p3 = inv_p**3
    jac = np.eye(STATE_DIM)
    jac[IDX_X, IDX_PX] = length * (inv_p + px * px * inv_p3)
    jac[IDX_X, IDX_PY] = length * px * py * inv_p3
    jac[IDX_X, IDX_DELTA] = -length * px * c * inv_p3
    jac[IDX_Y, IDX_PX] = length * px * py * inv_p3
    jac[IDX_Y, IDX_PY] = length * (inv_p + py * py * inv_p3)
    jac[IDX_Y, IDX_DELTA] = -length * py * c * inv_p3
    jac[IDX_Z, IDX_PX] = -length * c * px * inv_p3
    jac[IDX_Z, IDX_PY] = -length * c * py * inv_p3
    jac[IDX_Z, IDX_DELTA] = length * (-beta0_sq * inv_p + c * c * inv_p3)
    return jac


class _Dual:
    """Value with its derivatives with respect to (x, px, py, delta) (forward-mode differentiation)."""

    __slots__ = ("v", "d")

    def __init__(self, v: float, d: npt.NDArray[np.floating] | None = None) -> None:
        self.v = v
        self.d = np.zeros(BEND_VARS) if d is None else d

    @staticmethod
    def _lift(other):
        return other if isinstance(other, _Dual) else _Dual(float(other))

    def __add__(self, other):
        other = self._lift(other)
        return _Dual(self.v + other.v, self.d + other.d)

    __radd__ = __add__

    def __sub__(self, other):
        other = self._lift(other)
        return _Dual(self.v - other.v, self.d - other.d)

    def __rsub__(self, other):
        return self._lift(other) - self

    def __neg__(self):
        return _Dual(-self.v, -self.d)

    def __mul__(self, other):
        other = self._lift(other)
        return _Dual(self.v * other.v, self.d * other.v + other.d * self.v)

    __rmul__ = __mul__

    def __truediv__(self, other):
        other = self._lift(other)
        return _Dual(self.v / other.v, (self.d - other.d * (self.v / other.v)) / other.v)

    def __rtruediv__(self, other):
        return self._lift(other) / self


def _sqrt(a):
    if isinstance(a, _Dual):
        root = math.sqrt(a.v)
        return _Dual(root, a.d / (TWO * root))
    return math.sqrt(a) if a > 0.0 else math.nan


def _atan2(y, x):
    if isinstance(y, _Dual):
        norm = x.v * x.v + y.v * y.v
        return _Dual(math.atan2(y.v, x.v), (x.v * y.d - y.v * x.d) / norm)
    return math.atan2(y, x)


def _bend_body(x0, px, py, delta, h: float, length: float, beta0_sq: float):
    """Closed-form bend body for h > 0; works on floats and on _Dual values. Returns (x1, px1, dphi).

    dphi is the deviation of the turning angle from h L.
    """
    # Every quantity is written as a small deviation from its on-axis value, so no digits are lost to cancellation
    # (the naive (u1 - 1) / h loses about eps / h at small amplitude).
    q_tr = TWO * delta + beta0_sq * (delta * delta) - py * py
    q = q_tr - px * px
    p_long = _sqrt(1.0 + q)
    theta = h * length
    cos_t, sin_t = math.cos(theta), math.sin(theta)
    half_sin = math.sin(0.5 * theta)
    shift = h * x0 - q / (1.0 + p_long)
    t_val = shift * cos_t + px * sin_t
    t_minus_shift = px * sin_t - shift * (TWO * half_sin * half_sin)
    w = q + t_minus_shift * (t_val + shift)
    root = _sqrt(1.0 + w)
    px1 = px * cos_t - shift * sin_t
    p1 = _sqrt(1.0 + q_tr - px1 * px1)
    dphi = _atan2(p1 * px - px1 * p_long, px1 * px + p1 * p_long)
    return (t_val + w / (1.0 + root)) / h, px1, dphi


def rigor_bend_map(vec: npt.NDArray[np.floating], curvature: float, length: float, beta0_sq: float) \
        -> npt.NDArray[np.floating]:
    """
    Exact map of the bend-body Hamiltonian H = delta - (1 + h x) P + h x + h^2 x^2 / 2 (h != 0).

    In the bend plane the particle moves on a circle about the point (u0 - P, px) / h of the local frame; the exit is
    the intersection with the exit plane. The vertical motion is a drift with the same path length.
    """
    sign = 1.0 if curvature > 0.0 else -1.0
    h = sign * curvature
    py, delta = vec[IDX_PY], vec[IDX_DELTA]
    x1, px1, dphi = _bend_body(sign * vec[IDX_X], sign * vec[IDX_PX], py, delta, h, length, beta0_sq)
    out = np.array(vec, dtype=float)
    out[IDX_X] = sign * x1
    out[IDX_PX] = sign * px1
    out[IDX_Y] += py * (length + dphi / h)
    out[IDX_Z] += -beta0_sq * delta * length - (1.0 + beta0_sq * delta) * dphi / h
    return out


def rigor_bend_jacobian(vec: npt.NDArray[np.floating], curvature: float, length: float, beta0_sq: float) \
        -> npt.NDArray[np.floating]:
    """Jacobian of rigor_bend_map (exact derivative, by forward-mode differentiation of the closed form)."""
    sign = 1.0 if curvature > 0.0 else -1.0
    h = sign * curvature

    def seed(value: float, index: int) -> _Dual:
        d = np.zeros(BEND_VARS)
        d[index] = 1.0
        return _Dual(value, d)

    py, delta = seed(vec[IDX_PY], BEND_PY), seed(vec[IDX_DELTA], BEND_DELTA)
    x1, px1, dphi = _bend_body(seed(sign * vec[IDX_X], BEND_X), seed(sign * vec[IDX_PX], BEND_PX), py, delta, h,
                               length, beta0_sq)
    y_inc = py * (length + dphi / h)
    z_inc = -beta0_sq * delta * length - (1.0 + beta0_sq * delta) * dphi / h
    jac = np.eye(STATE_DIM)
    for k, col in enumerate((IDX_X, IDX_PX, IDX_PY, IDX_DELTA)):
        jac[IDX_X, col] = x1.d[k]
        jac[IDX_PX, col] = px1.d[k]
        jac[IDX_Y, col] = y_inc.d[k]
        jac[IDX_PY, col] = 1.0 if col == IDX_PY else 0.0
        jac[IDX_Z, col] = z_inc.d[k]
        jac[IDX_DELTA, col] = 1.0 if col == IDX_DELTA else 0.0
    if sign < 0.0:
        # The mirror (x, px) -> (-x, -px) flips the signs of the corresponding rows and columns: J = m J' m
        mirror = np.ones(STATE_DIM)
        mirror[[IDX_X, IDX_PX]] = -1.0
        jac = mirror[:, np.newaxis] * jac * mirror[np.newaxis, :]
    return jac


def _steering_body(px, py, delta, fx: float, fy: float, force: float, length: float, beta0_sq: float):
    """
    Closed-form steering body for a constant force (fx, fy) per length with |F| = force > 0; works on floats and on
    _Dual values. Returns (x_inc, y_inc, z_inc, px1, py1).

    The momentum p(s) = p0 + F s is linear in s and q(s) = P^2 = A - |p|^2 is a concave quadratic. With u the momentum
    component along F, q = Q - u^2, so the integrals of 1/P and s/P reduce to an arc angle and a square-root difference.
    """
    a_val = 1.0 + TWO * delta + beta0_sq * (delta * delta)
    px1 = px + fx * length
    py1 = py + fy * length
    p0 = _sqrt(a_val - px * px - py * py)
    p1 = _sqrt(a_val - px1 * px1 - py1 * py1)
    u0 = (px * fx + py * fy) / force
    kick = force * length
    # P0 - P1 = |F| L (2 u0 + |F| L) / (P0 + P1) is evaluated without cancellation
    k_ratio = (TWO * u0 + kick) / (p0 + p1)
    numer = length * (p0 + u0 * k_ratio)
    denom = p0 * p1 + u0 * (u0 + kick)
    i_one = _atan2(force * numer, denom) / force  # integral of 1/P
    i_s = (length * k_ratio - u0 * i_one) / force  # integral of s/P
    return px * i_one + fx * i_s, py * i_one + fy * i_s, length - (1.0 + beta0_sq * delta) * i_one, px1, py1


def rigor_steering_map(vec: npt.NDArray[np.floating], fx: float, fy: float, length: float, beta0_sq: float) \
        -> npt.NDArray[np.floating]:
    """
    Exact map of a straight element with a constant transverse force (a thick steering magnet).

    Below a total kick |F| L of 1e-8 the symplectic drift-kick-drift composition is used.
    """
    force = math.hypot(fx, fy)
    if force * length < STEERING_SMALL_KICK:
        half = HALF * length
        mid = rigor_drift_map(vec, half, beta0_sq)
        return rigor_drift_map(rigor_kick_map(mid, RigorForce(fx=fx, fy=fy), length), half, beta0_sq)
    x_inc, y_inc, z_inc, px1, py1 = _steering_body(
        vec[IDX_PX], vec[IDX_PY], vec[IDX_DELTA], fx, fy, force, length, beta0_sq)
    out = np.array(vec, dtype=float)
    out[IDX_X] += x_inc
    out[IDX_Y] += y_inc
    out[IDX_Z] += z_inc
    out[IDX_PX] = px1
    out[IDX_PY] = py1
    return out


def rigor_steering_jacobian(vec: npt.NDArray[np.floating], fx: float, fy: float, length: float, beta0_sq: float) \
        -> npt.NDArray[np.floating]:
    """Jacobian of rigor_steering_map (exact derivative, by forward-mode differentiation of the closed form)."""
    force = math.hypot(fx, fy)
    if force * length < STEERING_SMALL_KICK:
        # The constant force has no gradient, so the kick Jacobian is the identity
        half = HALF * length
        mid = rigor_drift_map(vec, half, beta0_sq)
        kicked = rigor_kick_map(mid, RigorForce(fx=fx, fy=fy), length)
        return rigor_drift_jacobian(kicked, half, beta0_sq) @ rigor_drift_jacobian(vec, half, beta0_sq)

    def seed(value: float, index: int) -> _Dual:
        d = np.zeros(BEND_VARS)
        d[index] = 1.0
        return _Dual(value, d)

    x_inc, y_inc, z_inc, px1, py1 = _steering_body(
        seed(vec[IDX_PX], BEND_PX), seed(vec[IDX_PY], BEND_PY), seed(vec[IDX_DELTA], BEND_DELTA), fx, fy, force,
        length, beta0_sq)
    jac = np.eye(STATE_DIM)
    for k, col in enumerate((IDX_X, IDX_PX, IDX_PY, IDX_DELTA)):
        if k == BEND_X:
            continue
        jac[IDX_X, col] = x_inc.d[k]
        jac[IDX_PX, col] = px1.d[k]
        jac[IDX_Y, col] = y_inc.d[k]
        jac[IDX_PY, col] = py1.d[k]
        jac[IDX_Z, col] = z_inc.d[k]
    return jac


def rigor_kick_map(vec: npt.NDArray[np.floating], force: RigorForce, weight: float) -> npt.NDArray[np.floating]:
    """Thin kick (px, py) += weight * F(x, y)."""
    out = np.array(vec, dtype=float)
    out[IDX_PX] += weight * force.fx
    out[IDX_PY] += weight * force.fy
    return out


def rigor_kick_jacobian(force: RigorForce, weight: float) -> npt.NDArray[np.floating]:
    """Jacobian of rigor_kick_map."""
    jac = np.eye(STATE_DIM)
    jac[IDX_PX, IDX_X] = weight * force.gxx
    jac[IDX_PX, IDX_Y] = weight * force.gxy
    jac[IDX_PY, IDX_X] = weight * force.gxy
    jac[IDX_PY, IDX_Y] = weight * force.gyy
    return jac


def rigor_rhs(
    vec: npt.NDArray[np.floating], curvature: float, force: RigorForce, beta0_sq: float
) -> npt.NDArray[np.floating]:
    """Right-hand side d(vec)/ds of the full equations of motion."""
    x, px, py, delta = vec[IDX_X], vec[IDX_PX], vec[IDX_PY], vec[IDX_DELTA]
    p_long = _longitudinal_momentum(vec, beta0_sq)
    scale = (1.0 + curvature * x) / p_long
    out = np.zeros(STATE_DIM)
    out[IDX_X] = scale * px
    out[IDX_PX] = curvature * (p_long - 1.0) - curvature * curvature * x + force.fx
    out[IDX_Y] = scale * py
    out[IDX_PY] = force.fy
    out[IDX_Z] = 1.0 - scale * (1.0 + beta0_sq * delta)
    return out


def rigor_thin_kick(
    vec: npt.NDArray[np.floating], field: FieldFunction, want_jacobian: bool
) -> tuple[npt.NDArray[np.floating], npt.NDArray[np.floating]]:
    """Single thin kick (weight 1) of the transverse force, used by zero-length elements."""
    force = field(vec[IDX_X], vec[IDX_Y])
    tmat = rigor_kick_jacobian(force, 1.0) if want_jacobian else np.eye(STATE_DIM)
    return rigor_kick_map(vec, force, 1.0), tmat


def rigor_body(
    vec: npt.NDArray[np.floating], curvature: float, length: float, beta0_sq: float, want_jacobian: bool
) -> tuple[npt.NDArray[np.floating], npt.NDArray[np.floating]]:
    """
    Exact force-free body of the canonical_rigor tracking: a drift (curvature 0) or a bend body.

    Returns:
        The final vector and the Jacobian (identity if it was not requested).
    """
    eye = np.eye(STATE_DIM)
    if curvature == 0.0:
        jac = rigor_drift_jacobian(vec, length, beta0_sq) if want_jacobian else eye
        return rigor_drift_map(vec, length, beta0_sq), jac
    jac = rigor_bend_jacobian(vec, curvature, length, beta0_sq) if want_jacobian else eye
    return rigor_bend_map(vec, curvature, length, beta0_sq), jac


def rigor_step(
    vec: npt.NDArray[np.floating],
    ds: float,
    beta0_sq: float,
    want_jacobian: bool,
    method: str,
    curvature: float,
    field: FieldFunction,
    fixed_delta_straight: bool = False,
) -> tuple[npt.NDArray[np.floating], npt.NDArray[np.floating]]:
    """
    One step of the canonical_rigor tracking. With fixed_delta_straight (canonical_fixed_delta, curvature 0) the
    force-free body is the fixed-delta drift and midpoint / rk4 integrate the fixed-delta equations of motion.

    The symplectic methods compose the exact drift (or, for h != 0, the exact bend body) with thin kicks of the
    transverse force; midpoint and rk4 integrate the full equations of motion. For the latter the Jacobian is that of
    the second-order symplectic step evaluated at the start of the step (an approximation).

    Returns:
        The final vector and the step Jacobian (identity if it was not requested).
    """
    eye = np.eye(STATE_DIM)

    def body(v, length):
        if fixed_delta_straight:
            jac = fixed_delta_drift_jacobian(v, length, beta0_sq) if want_jacobian else eye
            return fixed_delta_drift_map(v, length, beta0_sq), jac
        return rigor_body(v, curvature, length, beta0_sq, want_jacobian)

    def kick(v, length):
        force = field(v[IDX_X], v[IDX_Y])
        jac = rigor_kick_jacobian(force, length) if want_jacobian else eye
        return rigor_kick_map(v, force, length), jac

    def symplectic2(v, length):
        v1, m1 = body(v, HALF * length)
        v2, mk = kick(v1, length)
        v3, m3 = body(v2, HALF * length)
        return v3, (m3 @ mk @ m1 if want_jacobian else eye)

    def rhs(v):
        if fixed_delta_straight:
            return fixed_delta_rhs(v, field(v[IDX_X], v[IDX_Y]), beta0_sq)
        return rigor_rhs(v, curvature, field(v[IDX_X], v[IDX_Y]), beta0_sq)

    if method == 'symplectic1':
        v1, mk = kick(vec, ds)
        v2, mb = body(v1, ds)
        return v2, (mb @ mk if want_jacobian else eye)
    if method == 'symplectic2':
        return symplectic2(vec, ds)
    if method == 'symplectic4':
        ds_1 = ds / (TWO - TWO**YOSHIDA_EXPONENT)
        ds_0 = ds - TWO * ds_1
        v1, m1 = symplectic2(vec, ds_1)
        v2, m2 = symplectic2(v1, ds_0)
        v3, m3 = symplectic2(v2, ds_1)
        return v3, (m3 @ m2 @ m1 if want_jacobian else eye)
    if method == 'midpoint':
        k1 = rhs(vec)
        out = vec + ds * rhs(vec + HALF * ds * k1)
    elif method == 'rk4':
        k1 = rhs(vec)
        k2 = rhs(vec + HALF * ds * k1)
        k3 = rhs(vec + HALF * ds * k2)
        k4 = rhs(vec + ds * k3)
        out = vec + ds * (RK4_OUTER_WEIGHT * (k1 + k4) + RK4_INNER_WEIGHT * (k2 + k3))
    else:
        raise ValueError(f'Unknown integration method: {method}')
    return out, (symplectic2(vec, ds)[1] if want_jacobian else eye)
