# python/linear_magnet_util.py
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

"""Exact canonical maps of linear magnets (quadrupole, dipole) in 6D coordinates.

Each transverse plane obeys the strict second-order Hamiltonian

    H = p^2 / 2 + K x^2 / 2 - f x,

where K is the focusing strength and f(delta) the constant force of the element (zero for a quadrupole, h delta for the
horizontal plane of a dipole with h = 1 / rho). The flow is linear and uses the entire functions C, S, T and W of K:

    x(s) = C x0 + S p0 + f T,    p(s) = -K S x0 + C p0 + f S.

The path length follows from dz/ds = dH/d(delta) = -(df/d delta) x, so z changes only through the bending field.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final, Tuple

import numpy as np
import numpy.typing as npt

STATE_DIM: Final = 6
# |K s^2| below this value uses the Taylor series of the basis functions, above it the closed forms
SERIES_LIMIT: Final = 4.0
# Number of Taylor terms (|K s^2| < SERIES_LIMIT converges far below machine precision)
SERIES_TERMS: Final = 20


@dataclass(frozen=True)
class PlaneStrength:
    """Strengths of one transverse plane at a given delta.

    Attributes:
        k: Focusing strength K [1/m^2] in the canonical force dp/ds = -K x + f.
        f: Constant force f [1/m] at the given delta.
        f_d: df/d(delta).
    """

    k: float = 0.0
    f: float = 0.0
    f_d: float = 0.0


def _factorials() -> npt.NDArray[np.floating]:
    """Factorials 0! .. (2 * SERIES_TERMS + 4)!."""
    out = np.ones(2 * SERIES_TERMS + 5)
    for n in range(1, len(out)):
        out[n] = out[n - 1] * n
    return out


_FACT: Final = _factorials()


def basis_functions(k: float, s: npt.NDArray[np.floating]) -> Tuple[npt.NDArray[np.floating], ...]:
    """Basis functions C, S, T, W of the equation x'' = -k x.

    C = cos(sqrt(k) s), S = sin(sqrt(k) s) / sqrt(k), T = (1 - C) / k and W = (s - S) / k (cosh/sinh for k < 0),
    continued analytically to k = 0. They obey C' = -k S, S' = C, T' = S, W' = T.

    Args:
        k: Focusing strength [1/m^2].
        s: Positions [m], any shape.

    Returns:
        C, S, T, W, each with the shape of s.
    """
    s = np.asarray(s, dtype=float)
    z = k * s * s
    big = np.abs(z) >= SERIES_LIMIT
    # Taylor series in z = k s^2
    c_ser = np.zeros_like(s)
    s_ser = np.zeros_like(s)
    t_ser = np.zeros_like(s)
    w_ser = np.zeros_like(s)
    power = np.ones_like(s)
    zs = np.where(big, 0.0, z)
    for n in range(SERIES_TERMS):
        c_ser += power / _FACT[2 * n]
        s_ser += power / _FACT[2 * n + 1]
        t_ser += power / _FACT[2 * n + 2]
        w_ser += power / _FACT[2 * n + 3]
        power = power * (-zs)
    s2 = s * s
    c_ser, s_ser, t_ser, w_ser = c_ser, s * s_ser, s2 * t_ser, s2 * s * w_ser
    if not np.any(big):
        return c_ser, s_ser, t_ser, w_ser
    # Closed forms (evaluated only where |k s^2| is large, so k != 0 and s != 0)
    sb = np.where(big, s, 1.0)
    kb = k if k != 0.0 else 1.0
    root = np.sqrt(abs(kb))
    arg = root * sb
    if kb > 0.0:
        c_cl, s_cl = np.cos(arg), np.sin(arg) / root
    else:
        c_cl, s_cl = np.cosh(arg), np.sinh(arg) / root
    t_cl = (1.0 - c_cl) / kb
    w_cl = (sb - s_cl) / kb
    return np.where(big, c_cl, c_ser), np.where(big, s_cl, s_ser), np.where(big, t_cl, t_ser), np.where(big, w_cl, w_ser)


@dataclass(frozen=True)
class PlaneResult:
    """Result of one plane at the positions s (N is the number of positions).

    Attributes:
        x: Position at s, shape (N,).
        p: Canonical momentum at s, shape (N,).
        dz: Path-length change accumulated up to s, shape (N,).
        jac: d(x, p)/d(x0, p0), shape (N, 2, 2).
        d_delta: d(x, p)/d(delta) at fixed initial values, shape (N, 2).
        dz_dv: d(dz)/d(x0, p0), shape (N, 2).
        dz_ddelta: d(dz)/d(delta), shape (N,).
    """

    x: npt.NDArray[np.floating]
    p: npt.NDArray[np.floating]
    dz: npt.NDArray[np.floating]
    jac: npt.NDArray[np.floating]
    d_delta: npt.NDArray[np.floating]
    dz_dv: npt.NDArray[np.floating]
    dz_ddelta: npt.NDArray[np.floating]


def plane_solution(x0: float, p0: float, strength: PlaneStrength, s: npt.NDArray[np.floating]) -> PlaneResult:
    """Exact solution of one plane and its derivatives.

    Args:
        x0: Initial position [m].
        p0: Initial canonical momentum.
        strength: Strengths of the plane at the particle's delta.
        s: Positions from the entrance [m], shape (N,).

    Returns:
        The plane quantities at each s.
    """
    s = np.asarray(s, dtype=float)
    k, f, f_d = strength.k, strength.f, strength.f_d
    c, ss, t, w = basis_functions(k, s)
    x1 = c * x0 + ss * p0 + f * t
    p1 = -k * ss * x0 + c * p0 + f * ss
    jac = np.zeros((len(s), 2, 2))
    jac[:, 0, 0] = c
    jac[:, 0, 1] = ss
    jac[:, 1, 0] = -k * ss
    jac[:, 1, 1] = c
    d_delta = np.stack([f_d * t, f_d * ss], axis=1)
    # dz = -f_d * integral of x; the integrals of C, S, T are S, T, W
    dz = -f_d * (ss * x0 + t * p0 + f * w)
    dz_dv = -f_d * np.stack([ss, t], axis=1)
    return PlaneResult(x=x1, p=p1, dz=dz, jac=jac, d_delta=d_delta, dz_dv=dz_dv, dz_ddelta=-f_d * f_d * w)


def rotation6(tilt: float) -> npt.NDArray[np.floating]:
    """6x6 rotation of (x, y) and (px, py) by the tilt angle (identity on z and delta)."""
    ct, st = np.cos(tilt), np.sin(tilt)
    rmat = np.eye(STATE_DIM)
    rmat[0, 0], rmat[0, 2], rmat[2, 0], rmat[2, 2] = ct, st, -st, ct
    rmat[1, 1], rmat[1, 3], rmat[3, 1], rmat[3, 3] = ct, st, -st, ct
    return rmat


def linear_magnet_map(
    vec0: npt.NDArray[np.floating],
    s: npt.NDArray[np.floating],
    strength_x: PlaneStrength,
    strength_y: PlaneStrength,
    tilt: float = 0.0,
) -> Tuple[npt.NDArray[np.floating], npt.NDArray[np.floating]]:
    """Canonical map and Jacobian of a linear magnet up to the positions s.

    The planes are decoupled in the frame rotated by the tilt angle; the strengths are given in that frame.

    Args:
        vec0: Initial canonical vector, shape (6,).
        s: Positions from the entrance [m], shape (N,).
        strength_x: Strengths of the (rotated) horizontal plane.
        strength_y: Strengths of the (rotated) vertical plane.
        tilt: Tilt angle [rad].

    Returns:
        Canonical vectors of shape (6, N) and Jacobians of shape (N, 6, 6).
    """
    vec0 = np.asarray(vec0, dtype=float)
    s = np.asarray(s, dtype=float)
    rmat = rotation6(tilt) if tilt != 0.0 else np.eye(STATE_DIM)
    v = rmat @ vec0
    px = plane_solution(v[0], v[1], strength_x, s)
    py = plane_solution(v[2], v[3], strength_y, s)
    n = len(s)
    out = np.empty((STATE_DIM, n))
    out[0], out[1], out[2], out[3] = px.x, px.p, py.x, py.p
    out[4] = v[4] + px.dz + py.dz
    out[5] = v[5]
    jac = np.zeros((n, STATE_DIM, STATE_DIM))
    jac[:, 0:2, 0:2] = px.jac
    jac[:, 2:4, 2:4] = py.jac
    jac[:, 0:2, 5] = px.d_delta
    jac[:, 2:4, 5] = py.d_delta
    jac[:, 4, 0:2] = px.dz_dv
    jac[:, 4, 2:4] = py.dz_dv
    jac[:, 4, 4] = 1.0
    jac[:, 4, 5] = px.dz_ddelta + py.dz_ddelta
    jac[:, 5, 5] = 1.0
    if tilt != 0.0:
        out = rmat.T @ out
        jac = np.einsum('ji,njk,kl->nil', rmat, jac, rmat)
    return out, jac
