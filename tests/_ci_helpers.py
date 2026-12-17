# tests/_ci_helpers.py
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

"""Shared constants and assertion helpers for the CI pytest suites (`test_*_ci.py`).

The notebooks in this directory keep their own copies of these values for plotting and exploration; the CI
tests import them from here so that tolerances are defined in one place.
"""

from __future__ import annotations

import types

import numpy as np

ATOL = 1.0e-12
METHODS = ("midpoint", "rk4", "symplectic1", "symplectic2", "symplectic4")


def assert_close(actual, expected, atol: float = ATOL, err_msg: str = "") -> None:
    """Assert that two arrays (or scalars) agree within an absolute tolerance."""
    np.testing.assert_allclose(np.asarray(actual), np.asarray(expected), atol=atol, rtol=0.0, err_msg=err_msg)


STATE_DIM = 6
SYMPLECTIC_J6 = np.zeros((STATE_DIM, STATE_DIM))
for _k in (0, 2, 4):
    SYMPLECTIC_J6[_k, _k + 1], SYMPLECTIC_J6[_k + 1, _k] = 1.0, -1.0


def drift_map_reference(length: float, vector: np.ndarray) -> np.ndarray:
    """Analytic drift map in canonical variables (strict second order, H = (px^2 + py^2) / 2)."""
    x, px, y, py, z, delta = vector
    return np.array([x + length * px, px, y + length * py, py, z, delta])


def drift_matrix(length: float, vector: np.ndarray | None = None) -> np.ndarray:
    """Analytic Jacobian of the drift map (the map is linear, so the vector is unused)."""
    del vector
    tmat = np.eye(STATE_DIM)
    tmat[0, 1] = tmat[2, 3] = length
    return tmat


def numerical_jacobian(map_function, vector: np.ndarray, step: float = 1.0e-7) -> np.ndarray:
    """Central finite-difference Jacobian of a map between canonical vectors."""
    jac = np.zeros((STATE_DIM, STATE_DIM))
    for k in range(STATE_DIM):
        shift = np.zeros(STATE_DIM)
        shift[k] = step
        jac[:, k] = (map_function(vector + shift) - map_function(vector - shift)) / (2.0 * step)
    return jac


# ---------------------------------------------------------------------------------------------------------------------
# Linear-magnet reference: direct integration of the strict second-order Hamiltonian, independent of the closed forms.
# H = (px^2 + py^2) / 2 + (x, y) K (x, y)^T / 2 - f(delta) . (x, y), so dz/ds = -(df/d delta) . (x, y).
# ---------------------------------------------------------------------------------------------------------------------

ODE_RTOL = 1.0e-13
ODE_ATOL = 1.0e-17


def rotation_2d(tilt: float) -> np.ndarray:
    """Rotation of (x, y) into the frame of a magnet tilted by the given angle."""
    c, s = np.cos(tilt), np.sin(tilt)
    return np.array([[c, s], [-s, c]])


def linear_magnet_reference(vector: np.ndarray, positions, kmat: np.ndarray, force, force_d: np.ndarray) -> np.ndarray:
    """Canonical vectors of a linear magnet at the positions, from direct ODE integration.

    Args:
        vector: Entrance canonical vector (x, px, y, py, z, delta).
        positions: Positions from the entrance [m].
        kmat: 2x2 focusing matrix K (lab frame).
        force: Callable delta -> constant force f (2,).
        force_d: df/d(delta) (2,).

    Returns:
        Array of shape (6, N).
    """
    from scipy.integrate import solve_ivp

    ff = force(vector[5])

    def rhs(_s, state):
        pos = np.array([state[0], state[2]])
        dmom = -kmat @ pos + ff
        return [state[1], dmom[0], state[3], dmom[1], -force_d @ pos]

    positions = np.atleast_1d(np.asarray(positions, dtype=float))
    out = np.empty((STATE_DIM, len(positions)))
    for i, s_end in enumerate(positions):
        if s_end == 0.0:
            out[:, i] = vector
            continue
        sol = solve_ivp(rhs, (0.0, s_end), vector[:5], method="DOP853", rtol=ODE_RTOL, atol=ODE_ATOL)
        out[:5, i] = sol.y[:, -1]
        out[5, i] = vector[5]
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Alignment helpers: element offsets (dx, dy) and longitudinal offset (ds), shared by the CI suites.
# An element with offsets is a drift of ds, then the centred map applied to the coordinate relative to the offset,
# then the offset restored, then a drift of -ds.
# ---------------------------------------------------------------------------------------------------------------------

ALIGNMENT_CASES = (
    (1.0e-3, 0.0, 0.0),
    (0.0, -2.0e-3, 0.0),
    (0.0, 0.0, 3.0e-2),
    (1.5e-3, -8.0e-4, -2.0e-2),
)  # (dx, dy, ds) in metres


def aligned_reference(centred_map, vector: np.ndarray, dx: float, dy: float, ds: float) -> np.ndarray:
    """Expected exit vector of an element with offsets (dx, dy) and longitudinal offset ds.

    Args:
        centred_map: Callable mapping an entrance vector to the exit vector of the centred element.
        vector: Entrance canonical vector (x, px, y, py, z, delta).
        dx: Horizontal offset [m].
        dy: Vertical offset [m].
        ds: Longitudinal offset [m].
    """
    offset = np.array([dx, 0.0, dy, 0.0, 0.0, 0.0])
    return drift_map_reference(-ds, centred_map(drift_map_reference(ds, vector) - offset) + offset)


def aligned_matrix(tmat: np.ndarray, ds: float) -> np.ndarray:
    """Transfer matrix of a centred linear element after a longitudinal offset ds (drift, map, drift -ds)."""
    return drift_matrix(-ds) @ tmat @ drift_matrix(ds)


# ---------------------------------------------------------------------------------------------------------------------
# Multipole (sextupole / octupole) helpers, shared by the CI suites.
# ---------------------------------------------------------------------------------------------------------------------

MULTIPOLE_ORDER = {"midpoint": 2, "rk4": 4, "symplectic1": 1, "symplectic2": 2, "symplectic4": 4}
# Tolerances per order of accuracy (about 10x the largest error measured in the notebooks, both backends).
TRAJ_FD_ATOL_BY_ORDER = {1: 2.0e-6, 2: 1.0e-8, 4: 1.0e-8}
TRAJ_KICK_ATOL_BY_ORDER = {1: 5.0e-5, 2: 1.0e-9, 4: 1.0e-9}
# midpoint and rk4 build the quadrupole from an offset, so their zero-amplitude kick response has a floor of ~1e-7.
TRAJ_KICK_ATOL_BY_METHOD = {"midpoint": 2.0e-7, "rk4": 2.0e-7}
TRAJ_DELTA = 1.0e-4  # central finite difference in the momentum deviation
TRAJ_DS = 0.05
TRAJ_OFFSET = (0.002, 0.0, -0.001, 0.0, 0.0, 0.0)
TRAJ_DISP0 = (0.001, 0.0, 0.001, 0.0, 0.0, 0.0)


def with_method(elem, method: str):
    """Set the integration method of an element (or ring) and return it, for use in a call chain."""
    elem.set_integration_method(method)
    return elem


def multipole_trajectory(module, elem, method: str):
    """Transfer an offset particle with a dispersion through a multipole as an array; return the data for the checks.

    The multipole force does not depend on delta (strict second-order Hamiltonian), so the additive dispersion of the
    element vanishes and the dispersion array equals the entrance dispersion transported by the transfer matrices.
    """
    disp0 = module.Dispersion(np.array(TRAJ_DISP0))
    offset = np.array(TRAJ_OFFSET)
    disp = np.array(TRAJ_DISP0)
    shift = disp.copy()
    shift[5] = 1.0
    arr, _, disp_arr = with_method(elem, method).transfer_array(module.Coordinate(offset.copy()), ds=TRAJ_DS, disp0=disp0)
    arr_plus, _, _ = with_method(elem, method).transfer_array(module.Coordinate(offset + shift * TRAJ_DELTA), ds=TRAJ_DS)
    arr_minus, _, _ = with_method(elem, method).transfer_array(module.Coordinate(offset - shift * TRAJ_DELTA), ds=TRAJ_DS)
    single, _, _ = with_method(elem, method).transfer(module.Coordinate(offset.copy()), disp0=disp0, ds=TRAJ_DS)
    zero, _, _ = with_method(elem, method).transfer(module.Coordinate(np.zeros(STATE_DIM)), ds=TRAJ_DS)
    return {
        "vector": np.asarray(arr.vector, dtype=float),
        "end": np.asarray(arr.vector, dtype=float)[:, -1],
        "single": np.asarray(single.vector, dtype=float),
        "fd_x": (np.asarray(arr_plus.x) - np.asarray(arr_minus.x)) / (2.0 * TRAJ_DELTA),
        "fd_y": (np.asarray(arr_plus.y) - np.asarray(arr_minus.y)) / (2.0 * TRAJ_DELTA),
        "disp_x": np.asarray(disp_arr.x, dtype=float),
        "disp_y": np.asarray(disp_arr.y, dtype=float),
        "zero": np.asarray(zero.vector, dtype=float),
    }


def multipole_symplectic_residual(tmat: np.ndarray) -> float:
    """Largest deviation of M^T J M from J for a 6x6 transfer matrix."""
    return float(np.max(np.abs(tmat.T @ SYMPLECTIC_J6 @ tmat - SYMPLECTIC_J6)))


ELEMENT_CLASS_NAMES = ("Drift", "Steering", "Dipole", "Quadrupole", "Sextupole", "Octupole", "Lattice", "Ring")
CANONICAL2 = "canonical2"
GEOMETRIC = "geometric"


def tracking_backend(module, method: str):
    """Wrap an egret backend module so that the elements it builds start with the given tracking method.

    The default tracking method is canonical_rigor. The suites that check closed-form maps import their backends
    through this wrapper; the classes are subclasses of the originals, so isinstance still works.
    """

    def make_class(cls):
        def init(self, *args, **kwargs):
            cls.__init__(self, *args, **kwargs)
            self.tracking_method = method

        return type(cls.__name__, (cls,), {"__init__": init})

    namespace = types.SimpleNamespace()
    for name in dir(module):
        if not name.startswith("__"):
            setattr(namespace, name, getattr(module, name))
    for name in ELEMENT_CLASS_NAMES:
        setattr(namespace, name, make_class(getattr(module, name)))
    namespace.__name__ = module.__name__
    return namespace


def canonical2_backend(module):
    """Wrap an egret backend module so that the elements it builds start with the canonical2 tracking method."""
    return tracking_backend(module, CANONICAL2)
