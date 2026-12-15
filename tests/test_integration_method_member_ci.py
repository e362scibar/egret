# tests/test_integration_method_member_ci.py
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

"""CI checks of the integration method held by each element, in both backends."""

from __future__ import annotations

import numpy as np
import pytest

import egret.cpp as cppegret
import egret.python as pyegret

BACKENDS = [cppegret, pyegret]
METHODS = ["midpoint", "rk4", "symplectic1", "symplectic2", "symplectic4"]
DEFAULT_METHOD = "symplectic4"
LENGTH = 0.4
ANGLE = 0.05
K1 = 1.2
K2 = 30.0
DS = 0.05
PARITY_ATOL = 1.0e-12
START = np.array([2.0e-3, 1.0e-4, -1.5e-3, 2.0e-4, 0.0, 0.0])


def make_lattice(backend):
    """Lattice of a drift, a sextupole and a sub-lattice with a quadrupole and a sextupole."""
    inner = backend.Lattice("inner", [backend.Quadrupole("Q", LENGTH, K1), backend.Sextupole("S2", LENGTH, K2)])
    return backend.Lattice("lat", [backend.Drift("D", LENGTH), backend.Sextupole("S1", LENGTH, K2), inner])


def leaves(element):
    """All leaf elements below an element (or the element itself)."""
    children = element.elements
    if not children:
        return [element]
    return [leaf for child in children for leaf in leaves(child)]


@pytest.mark.parametrize("backend", BACKENDS)
def test_default_is_symplectic4(backend):
    assert backend.Sextupole("S", LENGTH, K2).integration_method == DEFAULT_METHOD
    assert make_lattice(backend).integration_method == DEFAULT_METHOD


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("method", METHODS)
def test_setting_on_a_lattice_reaches_every_leaf(backend, method):
    lattice = make_lattice(backend)
    lattice.set_integration_method(method)
    assert lattice.integration_method == method
    assert all(leaf.integration_method == method for leaf in leaves(lattice))


@pytest.mark.parametrize("backend", BACKENDS)
def test_property_setter_matches_the_method(backend):
    sext = backend.Sextupole("S", LENGTH, K2)
    sext.integration_method = "rk4"
    assert sext.integration_method == "rk4"


@pytest.mark.parametrize("backend", BACKENDS)
def test_unknown_method_raises(backend):
    with pytest.raises((ValueError, TypeError)):
        backend.Sextupole("S", LENGTH, K2).set_integration_method("euler")


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("method", METHODS)
def test_copies_and_partial_elements_keep_the_method(backend, method):
    sext = backend.Sextupole("S", LENGTH, K2)
    sext.set_integration_method(method)
    assert sext.partial_element_from_s(0.1).integration_method == method
    dip = backend.Dipole("B", LENGTH, ANGLE)
    dip.set_integration_method(method)
    assert dip.partial_element_from_s(0.1).integration_method == method
    lattice = make_lattice(backend)
    lattice.set_integration_method(method)
    copy = lattice.copy() if hasattr(lattice, "copy") else lattice.clone()
    assert copy.integration_method == method
    assert all(leaf.integration_method == method for leaf in leaves(copy))


@pytest.mark.parametrize("method", METHODS)
def test_cpp_and_python_agree_for_the_member_method(method):
    results = []
    for backend in BACKENDS:
        lattice = make_lattice(backend)
        lattice.set_integration_method(method)
        results.append(lattice.transfer_matrix(backend.Coordinate(START.copy()), DS))
    assert np.max(np.abs(results[0] - results[1])) < PARITY_ATOL


@pytest.mark.parametrize("backend", BACKENDS)
def test_member_method_changes_the_result(backend):
    lattice = make_lattice(backend)
    default = lattice.transfer_matrix(backend.Coordinate(START.copy()), DS)
    lattice.set_integration_method("symplectic1")
    assert np.max(np.abs(lattice.transfer_matrix(backend.Coordinate(START.copy()), DS) - default)) > PARITY_ATOL
