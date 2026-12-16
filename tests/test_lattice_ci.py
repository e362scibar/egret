# tests/test_lattice_ci.py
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

"""CI checks for Lattice and Ring (pytest counterpart of test_lattice_parity.ipynb)."""

from __future__ import annotations

import numpy as np
import pytest

import egret.cpp as _cppegret
import egret.python as _pyegret
from _ci_helpers import canonical2_backend

# The suites below check the strict second-order maps, so their backends start with canonical2 tracking.
cppegret = canonical2_backend(_cppegret)
pyegret = canonical2_backend(_pyegret)

from _ci_helpers import assert_close

BEND_ANGLE = np.pi / 8
K_OUTER = -1.8  # outer quadrupoles: horizontally defocusing
K_CENTER = 2.1  # centre quadrupole: horizontally focusing
ENERGY = 6.0e9  # beam energy [eV]; must exceed the electron rest energy
COORD = np.array([1.0e-3, 2.0e-4, -5.0e-4, 1.0e-4, 0.0, 0.0])
LENGTH = 4.5  # sum of the element lengths
ANGLE = 2.0 * BEND_ANGLE  # two bends


@pytest.fixture(params=[pyegret, cppegret], ids=["pyegret", "cppegret"])
def backend(request):
    return request.param


def cell_elements(module) -> list:
    """Synthetic double-bend cell (not an achromat): QO1 - drift - B - drift - QC - drift - B - drift - QO2."""
    return [
        module.Drift("d0", 0.4),
        module.Quadrupole("QO1", 0.3, K_OUTER),
        module.Drift("d1", 0.3),
        module.Dipole("B1", 1.0, BEND_ANGLE),
        module.Drift("d2", 0.1),
        module.Quadrupole("QC", 0.3, K_CENTER),
        module.Drift("d3", 0.1),
        module.Dipole("B2", 1.0, BEND_ANGLE),
        module.Drift("d4", 0.3),
        module.Quadrupole("QO2", 0.3, K_OUTER),
        module.Drift("d5", 0.4),
    ]


def zero(module):
    return module.Coordinate(np.zeros(6))


def product_of_elements(module, elements, ds: float = 0.05) -> np.ndarray:
    tmat = np.eye(6)
    for elem in elements:
        tmat = elem.transfer_matrix(zero(module), ds) @ tmat
    return tmat


def tune_from_trace(block: np.ndarray) -> float:
    return float(np.arccos(np.trace(block) / 2.0) / (2.0 * np.pi))


@pytest.fixture(scope="module")
def reference_matrix():
    """Cell matrix from the pyegret elements, used as the analytic reference for both backends."""
    return product_of_elements(pyegret, cell_elements(pyegret))


def test_length_angle_and_copy(backend):
    lat = backend.Lattice("cell", cell_elements(backend))
    assert_close(lat.length, LENGTH)
    assert_close(lat.angle, ANGLE)
    copied = lat.copy()
    assert_close(copied.length, LENGTH)
    assert copied is not lat


def test_transfer_matrix_is_ordered_product_of_elements(backend):
    lat = backend.Lattice("cell", cell_elements(backend))
    assert_close(lat.transfer_matrix(zero(backend), 0.05), product_of_elements(backend, cell_elements(backend)),
                 atol=1.0e-12, err_msg="composition")


def test_nested_sub_lattices_compose_to_flat_lattice(backend, reference_matrix):
    elements = cell_elements(backend)
    nested = backend.Lattice("cell", [backend.Lattice("first", elements[:6]), backend.Lattice("second", elements[6:])])
    assert_close(nested.transfer_matrix(zero(backend), 0.05), reference_matrix, atol=1.0e-12)


def test_array_end_equals_single_transfer(backend):
    lat = backend.Lattice("cell", cell_elements(backend))
    start = backend.Coordinate(COORD.copy())
    arr, _, _ = lat.transfer_array(start, ds=0.1, endpoint=True)
    single, _, _ = lat.transfer(backend.Coordinate(COORD.copy()))
    assert_close(np.asarray(arr.vector)[:, -1], single.vector, atol=1.0e-12)


def test_ring_tunes_equal_trace_tunes(backend, reference_matrix):
    ring = backend.Ring("R", cell_elements(backend), ENERGY)
    assert ring.update()
    assert_close([ring.tune_x, ring.tune_y],
                 [tune_from_trace(reference_matrix[0:2, 0:2]), tune_from_trace(reference_matrix[2:4, 2:4])],
                 atol=1.0e-9)


def test_periodic_dispersion_reproduces_after_one_turn(backend):
    ring = backend.Ring("R", cell_elements(backend), ENERGY)
    assert ring.update()
    disp0 = backend.Dispersion(np.asarray(ring.disp0.vector, dtype=float).copy(), 0.0)
    lat = backend.Lattice("cell", cell_elements(backend))
    out = lat.transfer(backend.Coordinate(np.zeros(6)), None, disp0, 0.05)[2]
    # eta_z accumulates (R56 is non-zero) and is not periodic; only the transverse part reproduces.
    assert_close(out.vector[:4], disp0.vector[:4], atol=1.0e-12, err_msg="dispersion periodicity")
    assert_close(np.asarray(ring.cood0.vector), np.zeros(6), atol=1.0e-12, err_msg="closed orbit")


def test_backends_agree_on_matrix_tunes_and_dispersion():
    py_lat = pyegret.Lattice("cell", cell_elements(pyegret))
    cpp_lat = cppegret.Lattice("cell", cell_elements(cppegret))
    assert_close(cpp_lat.transfer_matrix(zero(cppegret), 0.05), py_lat.transfer_matrix(zero(pyegret), 0.05),
                 atol=1.0e-12, err_msg="matrix parity")
    py_ring = pyegret.Ring("R", cell_elements(pyegret), ENERGY)
    cpp_ring = cppegret.Ring("R", cell_elements(cppegret), ENERGY)
    assert py_ring.update() and cpp_ring.update()
    assert_close([cpp_ring.tune_x, cpp_ring.tune_y], [py_ring.tune_x, py_ring.tune_y], atol=1.0e-9)
    assert_close(cpp_ring.disp0.vector, py_ring.disp0.vector, atol=1.0e-9)


@pytest.mark.parametrize("delta", [1.0e-3, -2.0e-3])
def test_off_momentum_closed_orbit_follows_dispersion(backend, delta):
    """Without chromaticity the off-momentum closed orbit is eta * delta and the 6D vector carries delta."""
    ring = backend.Ring("R", cell_elements(backend), ENERGY)
    assert ring.update(delta)
    cood0 = np.asarray(ring.cood0.vector, dtype=float)
    disp0 = np.asarray(ring.disp0.vector, dtype=float)
    assert_close(cood0[5], delta, err_msg="delta of the closed orbit")
    assert_close(cood0[:4], disp0[:4] * delta, atol=1.0e-8, err_msg="closed orbit vs eta * delta")
    assert disp0[4] == 0.0 and disp0[5] == 0.0


def test_update_is_independent_of_delta_for_optics(backend):
    on = backend.Ring("R", cell_elements(backend), ENERGY)
    off = backend.Ring("R", cell_elements(backend), ENERGY)
    assert on.update(0.0) and off.update(1.0e-2)
    assert_close([off.tune_x, off.tune_y], [on.tune_x, on.tune_y], atol=1.0e-8, err_msg="no chromaticity")
