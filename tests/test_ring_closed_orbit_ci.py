# tests/test_ring_closed_orbit_ci.py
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

"""CI checks that the closed-orbit search lands on the same orbit in pyegret and cppegret."""

from __future__ import annotations

import numpy as np
import pytest

import egret.cpp as cppegret
import egret.python as pyegret

from _ci_helpers import with_method

N_CELLS = 8
BEAM_ENERGY_EV = 6.0e9
QUAD_LENGTH = 0.3
QUAD_K1_F = 1.2
QUAD_K1_D = -1.1
BEND_LENGTH = 1.0
SEXTUPOLE_LENGTH = 0.2
SEXTUPOLE_K2 = 8.0
SEXTUPOLE_OFFSET = 1.0e-3
STEERING_KICK = 1.0e-5
STEERING_LENGTH = 0.1
ORBIT_PARITY_ATOL = 1.0e-13
ONE_TURN_RESIDUAL_ATOL = 1.0e-14
DELTAS = [0.0, 1.0e-3]


def make_ring(backend):
    """Build an 8-cell ring with an offset sextupole and a steering kick so the closed orbit is non-zero."""
    angle = 2.0 * np.pi / N_CELLS
    elements = []
    for i in range(N_CELLS):
        elements += [
            backend.Quadrupole(f"qf{i}", QUAD_LENGTH, QUAD_K1_F),
            backend.Drift(f"d1_{i}", 0.4),
            backend.Sextupole(f"sx{i}", SEXTUPOLE_LENGTH, SEXTUPOLE_K2, dx=SEXTUPOLE_OFFSET if i == 0 else 0.0),
            backend.Dipole(f"b{i}", BEND_LENGTH, angle),
            backend.Drift(f"d2_{i}", 0.4),
            backend.Quadrupole(f"qd{i}", QUAD_LENGTH, QUAD_K1_D),
            backend.Drift(f"d3_{i}", 0.3),
        ]
    elements.append(backend.Steering("st", STEERING_LENGTH, kick_x=STEERING_KICK, kick_y=-STEERING_KICK))
    return backend.Ring("ring", elements, BEAM_ENERGY_EV)


@pytest.mark.parametrize("delta", DELTAS)
def test_closed_orbit_parity(delta):
    """The pyegret and cppegret closed orbits agree to well below the simplex tolerance."""
    rings = {backend.__name__: make_ring(backend) for backend in (pyegret, cppegret)}
    for ring in rings.values():
        assert ring.update(delta)
    py, cpp = rings["egret.python"].cood0.vector, rings["egret.cpp"].cood0.vector
    assert np.max(np.abs(py[:4])) > 0.0
    assert np.max(np.abs(py[:4] - cpp[:4])) < ORBIT_PARITY_ATOL


@pytest.mark.parametrize("backend", [pyegret, cppegret], ids=["pyegret", "cppegret"])
def test_closed_orbit_is_fixed_point(backend):
    """One turn maps the closed orbit onto itself to Newton-refinement accuracy."""
    ring = make_ring(backend)
    assert ring.update()
    end = ring.transfer(ring.cood0)[0].vector
    assert np.max(np.abs(end[:4] - ring.cood0.vector[:4])) < ONE_TURN_RESIDUAL_ATOL


@pytest.mark.parametrize("backend", [pyegret, cppegret], ids=["pyegret", "cppegret"])
def test_warm_start_matches_cold_start(backend):
    """Repeated updates (warm start from the previous orbit) agree with a fresh ring (cold start)."""
    warm = make_ring(backend)
    assert warm.update()
    for delta in (0.0, 1.0e-3, 0.0):
        assert warm.update(delta)
        cold = make_ring(backend)
        assert cold.update(delta)
        assert np.max(np.abs(warm.cood0.vector[:4] - cold.cood0.vector[:4])) < ORBIT_PARITY_ATOL
        assert np.max(np.abs(warm.disp0.vector[:4] - cold.disp0.vector[:4])) < ORBIT_PARITY_ATOL


UPDATE_PARITY_ATOL = 1.0e-9
UPDATE_STEP_SIZES = [0.1, 0.05]
UPDATE_METHODS = ["symplectic1", "symplectic2", "symplectic4"]


@pytest.mark.parametrize("method", UPDATE_METHODS)
@pytest.mark.parametrize("ds", UPDATE_STEP_SIZES)
def test_update_honors_ds_and_method_in_both_backends(ds, method):
    """Ring.update(delta, ds) has the same signature and result in pyegret and cppegret for every method."""
    rings = {backend.__name__: make_ring(backend) for backend in (pyegret, cppegret)}
    for ring in rings.values():
        assert with_method(ring, method).update(0.0, ds)
    py, cpp = rings["egret.python"], rings["egret.cpp"]
    assert np.max(np.abs(py.cood0.vector[:4] - cpp.cood0.vector[:4])) < UPDATE_PARITY_ATOL
    assert np.max(np.abs(py.disp0.vector[:4] - cpp.disp0.vector[:4])) < UPDATE_PARITY_ATOL
    assert abs(py.tune_x - cpp.tune_x) < UPDATE_PARITY_ATOL
    assert abs(py.tune_y - cpp.tune_y) < UPDATE_PARITY_ATOL


def test_pyegret_update_uses_the_requested_method():
    """The integration method member is not ignored: a different method gives a different one-turn matrix."""
    fine = make_ring(pyegret)
    coarse = make_ring(pyegret)
    assert with_method(fine, "symplectic4").update(0.0, 0.1)
    assert with_method(coarse, "symplectic1").update(0.0, 0.1)
    assert abs(fine.tune_x - coarse.tune_x) > 0.0
