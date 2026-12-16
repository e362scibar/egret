# tests/test_phase_slip_ci.py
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
"""CI checks of the beta0 phase slip z' = (1 - beta0^2) delta in the canonical2 tracking method."""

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

BACKENDS = [cppegret, pyegret]
BEAM_ENERGY_EV = 1.0e9
ELECTRON_REST_ENERGY_EV = 510998.95
PHASE_SLIP = (ELECTRON_REST_ENERGY_EV / BEAM_ENERGY_EV) ** 2
LENGTH = 0.8
STEP = 0.1
DELTA = 2.0e-3
ATOL = 1.0e-13
SMALL_ENERGY_EV = 1.0
INITIAL_VECTOR = np.array([1.0e-4, 2.0e-5, -3.0e-4, 1.0e-5, 0.0, DELTA])
FACTORIES = {
    "drift": lambda b: b.Drift("D", LENGTH),
    "steering": lambda b: b.Steering("ST", LENGTH, 1.0e-4, -2.0e-4),
    "quadrupole": lambda b: b.Quadrupole("Q", LENGTH, 1.2),
    "dipole": lambda b: b.Dipole("B", LENGTH, 0.05),
    "sextupole": lambda b: b.Sextupole("S", LENGTH, 30.0),
}


def build(backend, kind: str, energy):
    elem = FACTORIES[kind](backend)
    if energy is not None:
        elem.set_beam_energy(energy)
    return elem


@pytest.mark.parametrize("kind", FACTORIES)
@pytest.mark.parametrize("backend", BACKENDS)
def test_phase_slip_is_added_to_map_vector(backend, kind):
    ref = build(backend, kind, None).map_vector(INITIAL_VECTOR, STEP)
    out = build(backend, kind, BEAM_ENERGY_EV).map_vector(INITIAL_VECTOR, STEP)
    expected = ref.copy()
    expected[4] += PHASE_SLIP * LENGTH * DELTA
    assert_close(out, expected, ATOL)


@pytest.mark.parametrize("kind", FACTORIES)
@pytest.mark.parametrize("backend", BACKENDS)
def test_phase_slip_is_added_to_map_vector_array(backend, kind):
    ref_elem = build(backend, kind, None)
    elem = build(backend, kind, BEAM_ENERGY_EV)
    ref = np.asarray(ref_elem.map_vector_array(INITIAL_VECTOR, STEP, True))
    out = np.asarray(elem.map_vector_array(INITIAL_VECTOR, STEP, True))
    s_ary = np.asarray(elem.s_array(STEP, True))
    expected = ref.copy()
    expected[4] += PHASE_SLIP * s_ary * DELTA
    assert_close(out, expected, ATOL)
    assert_close(out[:, -1], build(backend, kind, BEAM_ENERGY_EV).map_vector(INITIAL_VECTOR, STEP), ATOL)


@pytest.mark.parametrize("kind", FACTORIES)
@pytest.mark.parametrize("backend", BACKENDS)
def test_phase_slip_is_in_transfer_matrix(backend, kind):
    ref = np.asarray(build(backend, kind, None).transfer_matrix())
    out = np.asarray(build(backend, kind, BEAM_ENERGY_EV).transfer_matrix())
    expected = ref.copy()
    expected[4, 5] += PHASE_SLIP * LENGTH
    assert_close(out, expected, ATOL)


@pytest.mark.parametrize("kind", FACTORIES)
@pytest.mark.parametrize("backend", BACKENDS)
def test_phase_slip_is_in_transfer_matrix_array(backend, kind):
    ref_m, s_ref = build(backend, kind, None).transfer_matrix_array(None, STEP, True)
    out_m, s_out = build(backend, kind, BEAM_ENERGY_EV).transfer_matrix_array(None, STEP, True)
    expected = np.array(ref_m, dtype=float)
    expected[:, 4, 5] += PHASE_SLIP * np.asarray(s_ref)
    assert_close(np.asarray(s_out), np.asarray(s_ref), ATOL)
    assert_close(np.asarray(out_m), expected, ATOL)


@pytest.mark.parametrize("kind", ["drift", "steering", "quadrupole", "sextupole"])
@pytest.mark.parametrize("backend", BACKENDS)
def test_unset_energy_has_no_longitudinal_motion(backend, kind):
    """Without a beam energy beta0 = 1: straight elements leave z unchanged and the (z, delta) entry zero."""
    elem = build(backend, kind, None)
    assert elem.map_vector(INITIAL_VECTOR, STEP)[4] == 0.0
    assert elem.transfer_matrix()[4, 5] == 0.0


@pytest.mark.parametrize("backend", BACKENDS)
def test_parity_of_lattice_with_energy(backend):
    lat = backend.Lattice("lat", [backend.Drift("D", LENGTH), backend.Quadrupole("Q", LENGTH, 1.2)])
    lat.set_beam_energy(BEAM_ENERGY_EV)
    tmat = np.asarray(lat.transfer_matrix())
    assert tmat[4, 5] == pytest.approx(
        np.asarray(backend.Lattice("ref", [backend.Drift("D", LENGTH), backend.Quadrupole("Q", LENGTH, 1.2)]).transfer_matrix())[4, 5]
        + PHASE_SLIP * 2.0 * LENGTH,
        abs=ATOL,
    )


@pytest.mark.parametrize("kind", FACTORIES)
def test_cpp_python_parity(kind):
    results = [
        np.asarray(build(backend, kind, BEAM_ENERGY_EV).map_vector(INITIAL_VECTOR, STEP)) for backend in BACKENDS
    ]
    assert_close(results[0], results[1], ATOL)


@pytest.mark.parametrize("backend", BACKENDS)
def test_energy_below_rest_energy_raises_on_tracking(backend):
    elem = build(backend, "drift", SMALL_ENERGY_EV)
    with pytest.raises((ValueError, RuntimeError)):
        elem.map_vector(INITIAL_VECTOR, STEP)
