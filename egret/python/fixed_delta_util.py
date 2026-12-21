# python/fixed_delta_util.py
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

"""Closed-form maps of the fixed-delta (canonical_fixed_delta) tracking in canonical 6D coordinates.

With P = sqrt(1 + 2 delta + beta0^2 delta^2) a constant of motion, each transverse plane of a magnet with constant
curvature h and a linear field obeys x' = px / P, px' = -K x + f + h (P - 1). The flow is linear in the transverse
variables; the path length follows from z' = 1 - P_delta (1 + h x) - P_delta (px^2 + py^2) / (2 P^2) with
P_delta = dP / d(delta), integrated analytically, so the whole map is the flow of one Hamiltonian. See dynamics_notes
Memo 2026-012. This module mirrors cpp/src/fixed_delta_util.cpp.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Final

import numpy as np
import numpy.typing as npt

from .drift_util import IDX_DELTA, IDX_PX, IDX_PY, IDX_X, IDX_Y, IDX_Z, STATE_DIM
from .linear_magnet_util import rotation6

HALF: Final[float] = 0.5
TWO: Final[float] = 2.0
# Independent variables of the map: x, px, y, py, delta (in the tilted frame)
FD_VARS: Final[int] = 5
FD_X, FD_PX, FD_Y, FD_PY, FD_DELTA = range(FD_VARS)
# |K s^2| below this value uses the Taylor series of the basis functions, above it the closed forms
SERIES_LIMIT: Final[float] = 1.0
# Number of Taylor terms (|K s^2| < 1 converges far below machine precision)
SERIES_TERMS: Final[int] = 10


@dataclass(frozen=True)
class FixedDeltaPlane:
    """
    Linear transverse field of one plane in the element frame.

    Attributes:
        stiffness: K [1/m^2] of px' = -K x + force (h^2 + k1 for the bend plane of a combined-function dipole).
        curvature: h [1/m] of the plane (non-zero only in the bend plane); adds the dispersive force h (P - 1).
        force: Constant force [1/m] (steering-coil kick divided by the length).
    """

    stiffness: float = 0.0
    curvature: float = 0.0
    force: float = 0.0


class _Dual:
    """Value with its derivatives with respect to (x, px, y, py, delta) (forward-mode differentiation)."""

    __slots__ = ("v", "d")

    def __init__(self, v: float, d: npt.NDArray[np.floating] | None = None) -> None:
        self.v = v
        self.d = np.zeros(FD_VARS) if d is None else d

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


def _val(a) -> float:
    return a.v if isinstance(a, _Dual) else a


def _apply(a, func, dfunc):
    """Apply a scalar function (and its derivative) to a float or a dual number."""
    if isinstance(a, _Dual):
        return _Dual(func(a.v), a.d * dfunc(a.v))
    return func(a)


def _sqrt(a):
    return _apply(a, math.sqrt, lambda v: 1.0 / (TWO * math.sqrt(v)))


def _sin(a):
    return _apply(a, math.sin, math.cos)


def _cos(a):
    return _apply(a, math.cos, lambda v: -math.sin(v))


def _sinh(a):
    return _apply(a, math.sinh, math.cosh)


def _cosh(a):
    return _apply(a, math.cosh, math.sinh)


def _variable(v: float, index: int, dual: bool):
    if not dual:
        return v
    d = np.zeros(FD_VARS)
    d[index] = 1.0
    return _Dual(v, d)


_INV_FACT = [1.0 / math.factorial(n) for n in range(2 * SERIES_TERMS + 4)]


def _basis_functions(kappa, s: float):
    """
    Basis functions C = cos(sqrt(kappa) s), S = sin(sqrt(kappa) s) / sqrt(kappa), T = (1 - C) / kappa and
    W = (s - S) / kappa, continued analytically to kappa = 0 and to kappa < 0 (hyperbolic). A Taylor series in
    z = kappa s^2 is used for |z| < 1.
    """
    z = kappa * (s * s)
    if abs(_val(z)) < SERIES_LIMIT:
        c = s_ = t = w = 0.0 * kappa
        power = 1.0 + 0.0 * kappa
        for n in range(SERIES_TERMS):
            c = c + power * _INV_FACT[2 * n]
            s_ = s_ + power * _INV_FACT[2 * n + 1]
            t = t + power * _INV_FACT[2 * n + 2]
            w = w + power * _INV_FACT[2 * n + 3]
            power = power * (-z)
        return c, s_ * s, t * (s * s), w * (s * s * s)
    focusing = _val(kappa) > 0.0
    root = _sqrt(kappa if focusing else -kappa)
    theta = root * s
    c = _cos(theta) if focusing else _cosh(theta)
    s_ = (_sin(theta) if focusing else _sinh(theta)) / root
    return c, s_, (1.0 - c) / kappa, (s - s_) / kappa


def _solve_plane(x0, p0, plane: FixedDeltaPlane, mom, mom_d, s: float):
    """
    Closed-form solution of one plane: q = p / P obeys q' = -kappa x + phi with kappa = K / P and
    phi = (force + h (P - 1)) / P. The path-length change is -P_delta (h int x + int q^2 / 2).
    """
    q0 = p0 / mom
    kappa = plane.stiffness / mom
    phi = (plane.force + plane.curvature * (mom - 1.0)) / mom
    c, s_, t, w = _basis_functions(kappa, s)
    # int_0^s S^2 = W(2 s) / 4 and int_0^s C^2 = s - kappa int S^2, since C^2 + kappa S^2 = 1
    int_s2 = _basis_functions(kappa, TWO * s)[3] * 0.25
    q_s = phi - kappa * x0
    int_x = s_ * x0 + t * q0 + phi * w
    int_q2 = q_s * q_s * int_s2 + q0 * q0 * (s - kappa * int_s2) + q_s * q0 * (s_ * s_)
    x = c * x0 + s_ * q0 + phi * t
    p = mom * (-kappa * s_ * x0 + c * q0 + phi * s_)
    dz = -mom_d * (plane.curvature * int_x + HALF * int_q2)
    return x, p, dz


def _evolve(v, length: float, beta0_sq: float, plane_x: FixedDeltaPlane, plane_y: FixedDeltaPlane, dual: bool):
    v = [float(a) for a in v]
    x0 = _variable(v[IDX_X], FD_X, dual)
    px0 = _variable(v[IDX_PX], FD_PX, dual)
    y0 = _variable(v[IDX_Y], FD_Y, dual)
    py0 = _variable(v[IDX_PY], FD_PY, dual)
    delta = _variable(v[IDX_DELTA], FD_DELTA, dual)
    arg = 1.0 + TWO * delta + beta0_sq * (delta * delta)
    if not dual and arg <= 0.0:
        return [math.nan] * STATE_DIM
    mom = _sqrt(arg)
    mom_d = (1.0 + beta0_sq * delta) / mom
    x, px, dz_x = _solve_plane(x0, px0, plane_x, mom, mom_d, length)
    y, py, dz_y = _solve_plane(y0, py0, plane_y, mom, mom_d, length)
    z = v[IDX_Z] + length * (1.0 - mom_d) + dz_x + dz_y
    return [x, px, y, py, z, delta]


def fixed_delta_map(
    vec: npt.NDArray[np.floating],
    length: float,
    beta0_sq: float,
    plane_x: FixedDeltaPlane,
    plane_y: FixedDeltaPlane,
    tilt: float = 0.0,
) -> npt.NDArray[np.floating]:
    """
    Closed-form map of a linear magnet at a fixed momentum deviation.

    Args:
        vec: Canonical vector (x, px, y, py, z, delta) at the entrance.
        length: Length of the magnet [m].
        beta0_sq: Square of the reference velocity in units of c.
        plane_x: Field of the (tilted-frame) x plane.
        plane_y: Field of the (tilted-frame) y plane.
        tilt: Tilt angle [rad] about the s axis (the planes are defined in the tilted frame).

    Returns:
        Canonical vector at the exit; NaN components if P^2 is not positive.
    """
    rmat = rotation6(tilt) if tilt != 0.0 else None
    v = np.asarray(vec, dtype=float) if rmat is None else rmat @ np.asarray(vec, dtype=float)
    out = np.array(_evolve(v, length, beta0_sq, plane_x, plane_y, False), dtype=float)
    return out if rmat is None else rmat.T @ out


def fixed_delta_jacobian(
    vec: npt.NDArray[np.floating],
    length: float,
    beta0_sq: float,
    plane_x: FixedDeltaPlane,
    plane_y: FixedDeltaPlane,
    tilt: float = 0.0,
) -> npt.NDArray[np.floating]:
    """
    Jacobian of fixed_delta_map (exact derivative by forward-mode differentiation of the closed form).

    Returns:
        6 x 6 Jacobian at the given entrance vector.
    """
    rmat = rotation6(tilt) if tilt != 0.0 else None
    v = np.asarray(vec, dtype=float) if rmat is None else rmat @ np.asarray(vec, dtype=float)
    x, px, y, py, z, _ = _evolve(v, length, beta0_sq, plane_x, plane_y, True)
    jac = np.zeros((STATE_DIM, STATE_DIM))
    for row, dual in enumerate((x, px, y, py)):
        jac[row, :4] = dual.d[:4]
        jac[row, IDX_DELTA] = dual.d[FD_DELTA]
    jac[IDX_Z, :4] = z.d[:4]
    jac[IDX_Z, IDX_Z] = 1.0
    jac[IDX_Z, IDX_DELTA] = z.d[FD_DELTA]
    jac[IDX_DELTA, IDX_DELTA] = 1.0
    return jac if rmat is None else rmat.T @ jac @ rmat


def _drift_momenta(vec: npt.NDArray[np.floating], beta0_sq: float) -> tuple[float, float, float]:
    """P, dP/d(delta) and d^2P/d(delta)^2 at the momentum deviation of vec."""
    delta = float(vec[IDX_DELTA])
    mom = math.sqrt(1.0 + TWO * delta + beta0_sq * delta * delta)
    mom_d = (1.0 + beta0_sq * delta) / mom
    return mom, mom_d, (beta0_sq - mom_d * mom_d) / mom


def fixed_delta_drift_map(vec: npt.NDArray[np.floating], length: float, beta0_sq: float) -> npt.NDArray[np.floating]:
    """Fixed-delta drift, x += L px / P, with the analytic path-length change (K = 0 case of fixed_delta_map)."""
    mom, mom_d, _ = _drift_momenta(vec, beta0_sq)
    out = np.array(vec, dtype=float)
    out[IDX_X] += length * vec[IDX_PX] / mom
    out[IDX_Y] += length * vec[IDX_PY] / mom
    out[IDX_Z] += length * (1.0 - mom_d - HALF * mom_d / (mom * mom) * (vec[IDX_PX] ** 2 + vec[IDX_PY] ** 2))
    return out


def fixed_delta_drift_jacobian(
    vec: npt.NDArray[np.floating], length: float, beta0_sq: float
) -> npt.NDArray[np.floating]:
    """Jacobian of fixed_delta_drift_map."""
    mom, mom_d, mom_dd = _drift_momenta(vec, beta0_sq)
    inv_mom_sq = 1.0 / (mom * mom)
    px, py = float(vec[IDX_PX]), float(vec[IDX_PY])
    jac = np.eye(STATE_DIM)
    jac[IDX_X, IDX_PX] = length / mom
    jac[IDX_Y, IDX_PY] = length / mom
    jac[IDX_X, IDX_DELTA] = -length * px * mom_d * inv_mom_sq
    jac[IDX_Y, IDX_DELTA] = -length * py * mom_d * inv_mom_sq
    jac[IDX_Z, IDX_PX] = -length * mom_d * inv_mom_sq * px
    jac[IDX_Z, IDX_PY] = -length * mom_d * inv_mom_sq * py
    coeff_d = mom_dd * inv_mom_sq - TWO * mom_d * mom_d * inv_mom_sq / mom
    jac[IDX_Z, IDX_DELTA] = -length * (mom_dd + HALF * coeff_d * (px * px + py * py))
    return jac


def fixed_delta_rhs(vec: npt.NDArray[np.floating], force, beta0_sq: float) -> npt.NDArray[np.floating]:
    """
    Right-hand side d(vec)/ds of the fixed-delta equations of motion of a straight element (h = 0).

    Args:
        vec: Canonical vector.
        force: Transverse force F = -grad V (RigorForce) at (x, y).
        beta0_sq: Square of the reference velocity in units of c.

    Returns:
        d(vec)/ds.
    """
    delta = vec[IDX_DELTA]
    mom = math.sqrt(1.0 + TWO * delta + beta0_sq * delta * delta)
    mom_d = (1.0 + beta0_sq * delta) / mom
    out = np.zeros(STATE_DIM)
    out[IDX_X] = vec[IDX_PX] / mom
    out[IDX_Y] = vec[IDX_PY] / mom
    out[IDX_PX] = force.fx
    out[IDX_PY] = force.fy
    out[IDX_Z] = 1.0 - mom_d - HALF * mom_d / (mom * mom) * (vec[IDX_PX] ** 2 + vec[IDX_PY] ** 2)
    return out
