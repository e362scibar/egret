# tests/test_transfer_matrix_method_ci.py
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

"""CI checks that composite transfer matrices honor the integration method in both backends."""

from __future__ import annotations

import numpy as np
import pytest

import egret.cpp as cppegret
import egret.python as pyegret

from _ci_helpers import with_method

METHODS = ["midpoint", "rk4", "symplectic1", "symplectic2", "symplectic4"]
DS = 0.1
# Large amplitude, so that the sextupole and octupole kicks make the Jacobian depend on the method
START = np.array([-3.0e-3, 1.0e-4, 2.0e-3, -1.0e-4, 0.0, 0.0])
PARITY_ATOL = 1.0e-10
QUAD_LENGTH = 0.3
QUAD_K1 = 1.2
SEXTUPOLE_LENGTH = 0.2
SEXTUPOLE_K2 = 60.0
OCTUPOLE_LENGTH = 0.2
OCTUPOLE_K3 = 4.0e3
DRIFT_LENGTH = 0.4


def make_lattice(backend):
    """Build a short lattice with nonlinear elements at the top level and inside a sub-lattice."""
    sub = backend.Lattice(
        "sub",
        [
            backend.Sextupole("sx", SEXTUPOLE_LENGTH, SEXTUPOLE_K2),
            backend.Drift("d2", DRIFT_LENGTH),
            backend.Octupole("oc", OCTUPOLE_LENGTH, OCTUPOLE_K3),
        ],
    )
    return backend.Lattice(
        "top",
        [
            backend.Quadrupole("q1", QUAD_LENGTH, QUAD_K1),
            backend.Drift("d1", DRIFT_LENGTH),
            sub,
            backend.Quadrupole("q2", QUAD_LENGTH, -QUAD_K1),
        ],
    )


@pytest.mark.parametrize("method", METHODS)
def test_transfer_matrix_parity_follows_method(method):
    """cppegret and pyegret transfer matrices agree for every integration method."""
    py = pyegret.Coordinate(START.copy())
    cpp = cppegret.Coordinate(START.copy())
    m_py = with_method(make_lattice(pyegret), method).transfer_matrix(py, DS)
    m_cpp = with_method(make_lattice(cppegret), method).transfer_matrix(cpp, DS)
    assert np.max(np.abs(m_py - m_cpp)) < PARITY_ATOL


@pytest.mark.parametrize("method", METHODS)
def test_transfer_matrix_array_end_matches_transfer_matrix(method):
    """The last row of transfer_matrix_array equals transfer_matrix for the same method (pyegret)."""
    lat = make_lattice(pyegret)
    array, _ = with_method(lat, method).transfer_matrix_array(pyegret.Coordinate(START.copy()), DS, True)
    assert np.max(np.abs(array[-1] - with_method(lat, method).transfer_matrix(pyegret.Coordinate(START.copy()), DS))) < PARITY_ATOL


def test_transfer_matrix_depends_on_method():
    """Guard: the test lattice is sensitive to the method, so the parity tests above are meaningful."""
    m1 = with_method(make_lattice(pyegret), "symplectic1").transfer_matrix(pyegret.Coordinate(START.copy()), DS)
    m4 = with_method(make_lattice(pyegret), "symplectic4").transfer_matrix(pyegret.Coordinate(START.copy()), DS)
    assert np.max(np.abs(m1 - m4)) > PARITY_ATOL


@pytest.mark.parametrize("backend", [pyegret, cppegret], ids=["pyegret", "cppegret"])
@pytest.mark.parametrize("method", METHODS)
def test_tracking_only_matches_tracking_with_envelope(backend, method):
    """Skipping the Jacobian when no envelope or dispersion is requested does not change the coordinates."""
    lat = make_lattice(backend)
    cood = backend.Coordinate(START.copy())
    plain, no_evlp, no_disp = with_method(lat, method).transfer_array(cood, None, None, DS, True)
    assert no_evlp is None and no_disp is None
    full, _, _ = with_method(lat, method).transfer_array(cood, backend.Envelope(), None, DS, True)
    assert plain.vector.shape == full.vector.shape
    assert np.max(np.abs(plain.vector - full.vector)) < PARITY_ATOL
    assert np.max(np.abs(plain.s - full.s)) < PARITY_ATOL
    end_plain = with_method(lat, method).transfer(cood, None, None, DS)[0].vector
    assert np.max(np.abs(end_plain - plain.vector[:, -1])) < PARITY_ATOL
