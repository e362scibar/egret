# tests/test_tracking_method_member_ci.py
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
"""CI checks of the tracking method and beam energy held by each element, in both backends."""

from __future__ import annotations

import numpy as np
import pytest

import egret.cpp as cppegret
import egret.python as pyegret

BACKENDS = [cppegret, pyegret]
TRACKING_METHODS = ["canonical2", "canonical_rigor", "geometric", "canonical_fixed_delta"]
DEFAULT_TRACKING_METHOD = "canonical_fixed_delta"
LENGTH = 0.4
ANGLE = 0.05
K1 = 1.2
K2 = 30.0
RING_ENERGY_EV = 6.0e9
ELECTRON_REST_ENERGY_EV = 510998.95
BETA0_ATOL = 1.0e-15


def make_lattice(backend):
    """Lattice of a drift, a sextupole and a sub-lattice with a quadrupole and a dipole."""
    inner = backend.Lattice("inner", [backend.Quadrupole("Q", LENGTH, K1), backend.Dipole("B", LENGTH, ANGLE)])
    return backend.Lattice("lat", [backend.Drift("D", LENGTH), backend.Sextupole("S1", LENGTH, K2), inner])


def leaves(element):
    """All leaf elements below an element (or the element itself)."""
    children = element.elements
    if not children:
        return [element]
    return [leaf for child in children for leaf in leaves(child)]


@pytest.mark.parametrize("backend", BACKENDS)
def test_defaults(backend):
    sext = backend.Sextupole("S", LENGTH, K2)
    assert sext.tracking_method == DEFAULT_TRACKING_METHOD
    assert sext.beam_energy is None
    assert sext.beta0 == 1.0


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("method", TRACKING_METHODS)
def test_tracking_method_reaches_every_leaf(backend, method):
    lattice = make_lattice(backend)
    lattice.set_tracking_method(method)
    assert lattice.tracking_method == method
    assert all(leaf.tracking_method == method for leaf in leaves(lattice))


@pytest.mark.parametrize("backend", BACKENDS)
def test_property_setters(backend):
    sext = backend.Sextupole("S", LENGTH, K2)
    sext.tracking_method = "canonical_rigor"
    sext.beam_energy = RING_ENERGY_EV
    assert sext.tracking_method == "canonical_rigor"
    assert sext.beam_energy == RING_ENERGY_EV


@pytest.mark.parametrize("backend", BACKENDS)
def test_unknown_tracking_method_raises(backend):
    with pytest.raises((ValueError, TypeError)):
        backend.Sextupole("S", LENGTH, K2).set_tracking_method("canonical3")


@pytest.mark.parametrize("backend", BACKENDS)
def test_beam_energy_reaches_every_leaf_and_can_be_unset(backend):
    lattice = make_lattice(backend)
    lattice.set_beam_energy(RING_ENERGY_EV)
    assert all(leaf.beam_energy == RING_ENERGY_EV for leaf in leaves(lattice))
    lattice.set_beam_energy(None)
    assert all(leaf.beam_energy is None for leaf in leaves(lattice))


@pytest.mark.parametrize("backend", BACKENDS)
def test_beta0_follows_the_energy(backend):
    quad = backend.Quadrupole("Q", LENGTH, K1)
    quad.beam_energy = RING_ENERGY_EV
    gamma0 = RING_ENERGY_EV / ELECTRON_REST_ENERGY_EV
    assert abs(quad.beta0 - np.sqrt(1.0 - 1.0 / gamma0**2)) < BETA0_ATOL
    assert quad.beta0 < 1.0


@pytest.mark.parametrize("backend", BACKENDS)
def test_beta0_rejects_an_energy_below_the_rest_energy(backend):
    quad = backend.Quadrupole("Q", LENGTH, K1)
    quad.beam_energy = ELECTRON_REST_ENERGY_EV / 2.0
    with pytest.raises(ValueError):
        _ = quad.beta0


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("method", TRACKING_METHODS)
def test_copies_and_partial_elements_keep_the_settings(backend, method):
    dip = backend.Dipole("B", LENGTH, ANGLE)
    dip.set_tracking_method(method)
    dip.set_beam_energy(RING_ENERGY_EV)
    part = dip.partial_element_from_s(0.1)
    assert part.tracking_method == method
    assert part.beam_energy == RING_ENERGY_EV
    lattice = make_lattice(backend)
    lattice.set_tracking_method(method)
    lattice.set_beam_energy(RING_ENERGY_EV)
    copy = lattice.copy() if hasattr(lattice, "copy") else lattice.clone()
    assert copy.tracking_method == method
    assert all(leaf.tracking_method == method and leaf.beam_energy == RING_ENERGY_EV for leaf in leaves(copy))


@pytest.mark.parametrize("backend", BACKENDS)
def test_ring_gives_its_energy_to_every_element(backend):
    ring = backend.Ring("R", [make_lattice(backend)], RING_ENERGY_EV)
    assert ring.beam_energy == RING_ENERGY_EV
    assert ring.energy == RING_ENERGY_EV
    assert all(leaf.beam_energy == RING_ENERGY_EV for leaf in leaves(ring))
    with pytest.raises(ValueError):
        ring.set_beam_energy(None)


@pytest.mark.parametrize("backend", BACKENDS)
def test_ring_copy_keeps_the_settings(backend):
    ring = backend.Ring("R", [make_lattice(backend)], RING_ENERGY_EV)
    ring.set_tracking_method("canonical_rigor")
    copy = ring.copy()
    assert copy.tracking_method == "canonical_rigor"
    assert copy.beam_energy == RING_ENERGY_EV


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("method", ["canonical_rigor", "canonical_fixed_delta"])
def test_canonical_rigor_runs_for_every_leaf(backend, method):
    lat = make_lattice(backend)
    lat.tracking_method = method
    cood, _, _ = lat.transfer(backend.Coordinate(np.zeros(6)))
    assert np.all(np.isfinite(np.asarray(cood.vector)))
