# python/geometric_util.py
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

"""Conversions between canonical and geometric coordinates for the geometric tracking method.

The geometric state is g = (x, x', y, y', z, delta) with x' = px / (1 + delta). The geometric maps (the v0.3.3 maps)
keep z and delta unchanged. The helpers convert states and Jacobians to the canonical variables
(x, px, y, py, z, delta). All functions accept a single state of shape (6,) or a batch of shape (6, N).
"""

from __future__ import annotations

from typing import Tuple

import numpy as np
import numpy.typing as npt

STATE_DIM = 6
TRANSVERSE_DIM = 4
IDX_X, IDX_PX, IDX_Y, IDX_PY, IDX_Z, IDX_DELTA = range(STATE_DIM)


def to_geometric(canonical: npt.NDArray[np.floating]) -> npt.NDArray[np.floating]:
    """
    Geometric state (x, x', y, y', z, delta) of a canonical vector, with x' = px / (1 + delta).

    Args:
        canonical npt.NDArray[np.floating]: Canonical vector(s), shape (6,) or (6, N).

    Returns:
        npt.NDArray[np.floating]: Geometric state(s) with the same shape.
    """
    out = np.array(canonical, dtype=float)
    scale = 1.0 + out[IDX_DELTA]
    out[IDX_PX] = out[IDX_PX] / scale
    out[IDX_PY] = out[IDX_PY] / scale
    return out


def to_canonical(geometric: npt.NDArray[np.floating]) -> npt.NDArray[np.floating]:
    """
    Canonical vector (x, px, y, py, z, delta) of a geometric state, with px = (1 + delta) x'.

    Args:
        geometric npt.NDArray[np.floating]: Geometric state(s), shape (6,) or (6, N).

    Returns:
        npt.NDArray[np.floating]: Canonical vector(s) with the same shape.
    """
    out = np.array(geometric, dtype=float)
    scale = 1.0 + out[IDX_DELTA]
    out[IDX_PX] = out[IDX_PX] * scale
    out[IDX_PY] = out[IDX_PY] * scale
    return out


def geometric_jacobian(tmat: npt.NDArray[np.floating], disp: npt.NDArray[np.floating]) -> npt.NDArray[np.floating]:
    """
    Geometric Jacobian [[M, 0, eta], [0, 1, 0], [0, 0, 1]] from a 4x4 matrix and an additive dispersion.

    Args:
        tmat npt.NDArray[np.floating]: Transfer matrix at fixed delta, shape (4, 4) or (N, 4, 4).
        disp npt.NDArray[np.floating]: Additive dispersion, shape (4,) or (N, 4).

    Returns:
        npt.NDArray[np.floating]: Jacobian of shape (6, 6) or (N, 6, 6).
    """
    tmat = np.asarray(tmat, dtype=float)
    disp = np.asarray(disp, dtype=float)
    jac = np.zeros(tmat.shape[:-2] + (STATE_DIM, STATE_DIM))
    jac[..., :TRANSVERSE_DIM, :TRANSVERSE_DIM] = tmat
    jac[..., :TRANSVERSE_DIM, IDX_DELTA] = disp
    jac[..., IDX_Z, IDX_Z] = 1.0
    jac[..., IDX_DELTA, IDX_DELTA] = 1.0
    return jac


def geometric_jacobian_to_canonical(
    jac_geometric: npt.NDArray[np.floating],
    geometric_in: npt.NDArray[np.floating],
    geometric_out: npt.NDArray[np.floating],
) -> npt.NDArray[np.floating]:
    """
    Convert a geometric Jacobian into the Jacobian between canonical vectors: S(g_out) J S(g_in)^-1 with S = dc/dg.

    Args:
        jac_geometric npt.NDArray[np.floating]: Jacobian d g_out / d g_in, shape (6, 6) or (N, 6, 6).
        geometric_in npt.NDArray[np.floating]: Geometric state at the entrance, shape (6,).
        geometric_out npt.NDArray[np.floating]: Geometric state at the exit, shape (6,) or (6, N).

    Returns:
        npt.NDArray[np.floating]: Jacobian d c_out / d c_in, shape (6, 6) or (N, 6, 6).
    """
    jac = np.asarray(jac_geometric, dtype=float)
    g_out = np.asarray(geometric_out, dtype=float)
    scale_in = 1.0 + geometric_in[IDX_DELTA]
    s_in_inv = np.eye(STATE_DIM)
    s_in_inv[IDX_PX, IDX_PX] = s_in_inv[IDX_PY, IDX_PY] = 1.0 / scale_in
    s_in_inv[IDX_PX, IDX_DELTA] = -geometric_in[IDX_PX] / scale_in
    s_in_inv[IDX_PY, IDX_DELTA] = -geometric_in[IDX_PY] / scale_in
    batch = g_out.reshape(STATE_DIM, -1).T  # (N, 6)
    s_out = np.repeat(np.eye(STATE_DIM)[np.newaxis, :, :], batch.shape[0], axis=0)
    s_out[:, IDX_PX, IDX_PX] = s_out[:, IDX_PY, IDX_PY] = 1.0 + batch[:, IDX_DELTA]
    s_out[:, IDX_PX, IDX_DELTA] = batch[:, IDX_PX]
    s_out[:, IDX_PY, IDX_DELTA] = batch[:, IDX_PY]
    out = s_out @ (jac if jac.ndim == 3 else jac[np.newaxis]) @ s_in_inv
    return out if jac.ndim == 3 else out[0]


# ---------------------------------------------------------------------------------------------------------------------
# Linear magnets of the geometric tracking method: the v0.3.3 formulas at a relative momentum deviation delta, with the
# bending radius rho (1 + delta) and the gradient k1 / (1 + delta).
# ---------------------------------------------------------------------------------------------------------------------

IGNORE_THRESHOLD = 1.0e-15
HALF = 0.5
DRIFT_LIMIT_CUBIC = 6.0
PLANE_DIM = 2


def rotation_matrix(tilt: float) -> npt.NDArray[np.floating]:
    """
    4x4 rotation matrix of (x, x', y, y') by a tilt angle.
    """
    ct, st = np.cos(tilt), np.sin(tilt)
    return np.array([[ct, 0.0, st, 0.0], [0.0, ct, 0.0, st], [-st, 0.0, ct, 0.0], [0.0, -st, 0.0, ct]])


def quadrupole_matrix(length: float, k: float, tilt: float) -> npt.NDArray[np.floating]:
    """
    Transfer matrix of a quadrupole section with the effective gradient k (a drift for k = 0).

    Args:
        length float: Length of the section [m].
        k float: Effective gradient k1 / (1 + delta) [1/m^2].
        tilt float: Tilt angle [rad].

    Returns:
        npt.NDArray[np.floating]: 4x4 transfer matrix.
    """
    tmat = np.eye(4)
    if abs(k) == 0.0:
        tmat[0, 1] = length
        tmat[2, 3] = length
        return tmat
    sqrtk = np.sqrt(abs(k))
    psi = sqrtk * length
    mf = np.array([[np.cos(psi), np.sin(psi) / sqrtk], [-sqrtk * np.sin(psi), np.cos(psi)]])
    md = np.array([[np.cosh(psi), np.sinh(psi) / sqrtk], [sqrtk * np.sinh(psi), np.cosh(psi)]])
    tmat[0:2, 0:2] = md if k < 0.0 else mf
    tmat[2:4, 2:4] = mf if k < 0.0 else md
    if tilt != 0.0:
        rmat = rotation_matrix(tilt)
        tmat = rmat.T @ tmat @ rmat
    return tmat


def quadrupole_dispersion(
    vec: npt.NDArray[np.floating], length: float, k1: float, delta: float, tilt: float
) -> npt.NDArray[np.floating]:
    """
    Additive dispersion -k1 dM/dk1 / (1 + delta) of a quadrupole section for a vector relative to its center.

    Args:
        vec npt.NDArray[np.floating]: Vector (x, x', y, y') relative to the magnetic center.
        length float: Length of the section [m].
        k1 float: Gradient [1/m^2].
        delta float: Relative momentum deviation.
        tilt float: Tilt angle [rad].

    Returns:
        npt.NDArray[np.floating]: Dispersion vector; zero for a negligible gradient.
    """
    k = k1 / (1.0 + delta)
    if abs(k) < IGNORE_THRESHOLD:
        return np.zeros(4)
    sqrtk = np.sqrt(abs(k))
    psi = sqrtk * length
    cospsi, sinpsi = np.cos(psi), np.sin(psi)
    coshpsi, sinhpsi = np.cosh(psi), np.sinh(psi)
    mf1 = np.array([[sinpsi, -cospsi / sqrtk], [sqrtk * cospsi, sinpsi]]) * HALF * length * sqrtk
    mf2 = np.array([[0.0, sinpsi / sqrtk], [sqrtk * sinpsi, 0.0]]) * HALF
    md1 = np.array([[-sinhpsi, -coshpsi / sqrtk], [-sqrtk * coshpsi, -sinhpsi]]) * HALF * length * sqrtk
    md2 = np.array([[0.0, sinhpsi / sqrtk], [-sqrtk * sinhpsi, 0.0]]) * HALF
    mf, md = mf1 + mf2, md1 + md2
    tmat = np.zeros((4, 4))
    tmat[0:2, 0:2] = md if k < 0.0 else mf
    tmat[2:4, 2:4] = mf if k < 0.0 else md
    if tilt != 0.0:
        rmat = rotation_matrix(tilt)
        tmat = rmat.T @ tmat @ rmat
    # The blocks equal -k dM/dk at k = k1 / (1 + delta); dk/ddelta = -k / (1 + delta) gives the last factor
    return (tmat @ vec) / (1.0 + delta)


def thick_block(strength: float, length: float) -> Tuple[npt.NDArray[np.floating], npt.NDArray[np.floating]]:
    """
    Transfer block [[c, s], [-K s, c]] of x'' + K x = 0 over a section and its derivative with respect to K.

    Args:
        strength float: Focusing strength K [1/m^2]; negative values defocus.
        length float: Length of the section [m].

    Returns:
        Tuple of the 2x2 block and its derivative with respect to K (a drift for a negligible K).
    """
    c, s, ds_dk = 1.0, length, -(length**3) / DRIFT_LIMIT_CUBIC
    if abs(strength) >= IGNORE_THRESHOLD:
        root = np.sqrt(abs(strength))
        psi = root * length
        if strength > 0.0:
            c, s = np.cos(psi), np.sin(psi) / root
        else:
            c, s = np.cosh(psi), np.sinh(psi) / root
        ds_dk = (length * c - s) / (2.0 * strength)
    block = np.array([[c, s], [-strength * s, c]])
    derivative = np.array([[-HALF * length * s, ds_dk], [-HALF * (s + length * c), -HALF * length * s]])
    return block, derivative


def dipole_matrix(
    length: float, angle: float, k1: float, section_length: float, delta: float
) -> npt.NDArray[np.floating]:
    """
    Transfer matrix of a dipole section at the momentum deviation delta.

    Args:
        length float: Length of the whole dipole [m].
        angle float: Bending angle of the whole dipole [rad].
        k1 float: Gradient [1/m^2].
        section_length float: Length of the section from the entrance [m].
        delta float: Relative momentum deviation.

    Returns:
        npt.NDArray[np.floating]: 4x4 transfer matrix.
    """
    rho = (length / angle) * (1.0 + delta)
    tmat = np.eye(4)
    if k1 == 0.0:
        phi = section_length / rho
        tmat[0:2, 0:2] = np.array([[np.cos(phi), rho * np.sin(phi)], [-np.sin(phi) / rho, np.cos(phi)]])
        tmat[2, 3] = section_length
        return tmat
    k = k1 / (1.0 + delta)
    kx = k + 1.0 / rho**2
    ky = -k
    sqrtkx, sqrtky = np.sqrt(abs(kx)), np.sqrt(abs(ky))
    psix, psiy = sqrtkx * section_length, sqrtky * section_length
    if kx < 0.0:  # defocusing dipole
        tmat[0:2, 0:2] = np.array([[np.cosh(psix), np.sinh(psix) / sqrtkx], [sqrtkx * np.sinh(psix), np.cosh(psix)]])
        tmat[2:4, 2:4] = np.array([[np.cos(psiy), np.sin(psiy) / sqrtky], [-sqrtky * np.sin(psiy), np.cos(psiy)]])
    elif ky < 0.0:  # focusing dipole
        tmat[0:2, 0:2] = np.array([[np.cos(psix), np.sin(psix) / sqrtkx], [-sqrtkx * np.sin(psix), np.cos(psix)]])
        tmat[2:4, 2:4] = np.array([[np.cosh(psiy), np.sinh(psiy) / sqrtky], [sqrtky * np.sinh(psiy), np.cosh(psiy)]])
    else:  # both focusing dipole
        tmat[0:2, 0:2] = np.array([[np.cos(psix), np.sin(psix) / sqrtkx], [-sqrtkx * np.sin(psix), np.cos(psix)]])
        tmat[2:4, 2:4] = np.array([[np.cos(psiy), np.sin(psiy) / sqrtky], [-sqrtky * np.sin(psiy), np.cos(psiy)]])
    return tmat


def dipole_matrix_derivative(
    length: float, angle: float, k1: float, section_length: float, delta: float
) -> npt.NDArray[np.floating]:
    """
    Derivative dM/d(delta) of the transfer matrix of a dipole section (arguments as in dipole_matrix).
    """
    k = k1 / (1.0 + delta)
    rho = (length / angle) * (1.0 + delta)
    dk_x = -(k + 2.0 / rho**2) / (1.0 + delta)
    dk_y = k / (1.0 + delta)
    tmat = np.zeros((4, 4))
    tmat[0:2, 0:2] = thick_block(k + 1.0 / rho**2, section_length)[1] * dk_x
    tmat[2:4, 2:4] = thick_block(-k, section_length)[1] * dk_y
    return tmat


def dipole_inhomogeneous_dispersion(
    length: float, angle: float, k1: float, section_length: float, delta: float
) -> npt.NDArray[np.floating]:
    """
    Zero-orbit dispersion generated by the bending field over a dipole section (arguments as in dipole_matrix).
    """
    rho = (length / angle) * (1.0 + delta)
    kx = k1 / (1.0 + delta) + 1.0 / rho**2
    block, _ = thick_block(kx, section_length)
    return np.array([(1.0 - block[0, 0]) / (kx * rho), block[0, 1] / rho, 0.0, 0.0])


def dipole_inhomogeneous_dispersion_derivative(
    length: float, angle: float, k1: float, section_length: float, delta: float
) -> npt.NDArray[np.floating]:
    """
    Derivative of dipole_inhomogeneous_dispersion with respect to delta (arguments as in dipole_matrix).
    """
    rho0 = length / angle
    rho = rho0 * (1.0 + delta)
    kx = k1 / (1.0 + delta) + 1.0 / rho**2
    dkx = -(k1 / (1.0 + delta) + 2.0 / rho**2) / (1.0 + delta)
    block, derivative = thick_block(kx, section_length)
    drho = rho0
    d_eta_x = -derivative[0, 0] * dkx / (kx * rho) - (1.0 - block[0, 0]) * (dkx * rho + kx * drho) / (kx * rho) ** 2
    d_eta_xp = derivative[0, 1] * dkx / rho - block[0, 1] * drho / rho**2
    return np.array([d_eta_x, d_eta_xp, 0.0, 0.0])
