# tests/test_geometric_ring_v033_ci.py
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

"""Ring-level regression of the geometric tracking method against egret v0.3.3.

The reference (tests/reference/v033_geometric_ring_reference.json) holds the closed orbit, tunes, initial dispersion,
radiation integrals and emittances of a synthetic ring (bends, quadrupoles, an offset sextupole and a steering kick) at
three relative momentum deviations. Positions and slopes are compared in (x, x'); the canonical eta_px of the initial
dispersion corresponds to eta_x' = (eta_px - x') / (1 + delta). The radiation integrals are compared at delta = 0
only: at delta != 0 the envelope of egret >= 0.4 is canonical (x, px) while v0.3.3 used (x, x').
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

import egret.cpp as _cppegret
import egret.python as _pyegret
from _ci_helpers import GEOMETRIC, assert_close, tracking_backend
from _geometric_cases import RING_DELTAS, RING_STEP, make_ring

cppegret = tracking_backend(_cppegret, GEOMETRIC)
pyegret = tracking_backend(_pyegret, GEOMETRIC)

REFERENCE = json.loads((Path(__file__).parent / "reference" / "v033_geometric_ring_reference.json").read_text())
ORBIT_ATOL = 1.0e-10
TUNE_ATOL = 1.0e-9
DISPERSION_ATOL = 1.0e-7
INTEGRAL_RTOL = 1.0e-7
IDX_DELTA = 5
ORBIT_DELTA_STEP = 1.0e-5
ORBIT_DERIVATIVE_ATOL = 1.0e-5


@pytest.fixture(scope="module", params=[pyegret, cppegret], ids=["pyegret", "cppegret"])
def updated_rings(request):
    """Quantities of the synthetic ring after each update, as {delta: dict}."""
    ring = make_ring(request.param)
    out = {}
    for delta in RING_DELTAS:
        orbits = []
        for shifted in (delta + ORBIT_DELTA_STEP, delta - ORBIT_DELTA_STEP):
            probe = make_ring(request.param)
            assert probe.update(shifted, RING_STEP)
            orbits.append(np.array(probe.cood0.vector))
        assert ring.update(delta, RING_STEP)
        out[delta] = {
            "orbit_plus": orbits[0],
            "orbit_minus": orbits[1],
            "cood0": np.array(ring.cood0.vector),
            "disp0": np.array(ring.disp0.vector),
            "tune": [ring.tune_x, ring.tune_y],
            "integrals": [ring.I2, ring.I4, ring.I4u, ring.I4v, ring.I5u, ring.I5v],
            "emittance": [ring.emittance_x, ring.emittance_y],
        }
    return out


@pytest.mark.parametrize("delta", RING_DELTAS)
def test_closed_orbit_and_tunes(updated_rings, delta):
    result = updated_rings[delta]
    ref = REFERENCE[str(delta)]
    slopes = np.array(result["cood0"][:4])
    slopes[[1, 3]] /= 1.0 + delta
    assert_close(slopes, ref["cood0"], ORBIT_ATOL, "closed orbit")
    assert result["cood0"][IDX_DELTA] == delta
    assert_close(result["tune"], ref["tune"], TUNE_ATOL, "tunes")


@pytest.mark.parametrize("delta", [RING_DELTAS[0]])
def test_initial_dispersion(updated_rings, delta):
    result = updated_rings[delta]
    slopes = np.array(result["disp0"][:4])
    slopes[[1, 3]] = (slopes[[1, 3]] - result["cood0"][[1, 3]] / (1.0 + delta)) / (1.0 + delta)
    assert_close(slopes, REFERENCE[str(delta)]["disp0"], DISPERSION_ATOL, "dispersion")


@pytest.mark.parametrize("delta", RING_DELTAS)
def test_initial_dispersion_is_derivative_of_closed_orbit(updated_rings, delta):
    """The canonical initial dispersion is d(closed orbit)/d(delta); the dipoles' dispersion is exact (v0.3.3 was not)."""
    plus, minus = updated_rings[delta]["orbit_plus"], updated_rings[delta]["orbit_minus"]
    derivative = (plus[:4] - minus[:4]) / (2.0 * ORBIT_DELTA_STEP)
    assert_close(updated_rings[delta]["disp0"][:4], derivative, ORBIT_DERIVATIVE_ATOL, "dispersion")


def test_radiation_integrals_and_emittance_at_zero_delta(updated_rings):
    result = updated_rings[0.0]
    ref = REFERENCE["0.0"]
    np.testing.assert_allclose(result["integrals"], ref["integrals"], rtol=INTEGRAL_RTOL, atol=0.0)
    np.testing.assert_allclose(result["emittance"], ref["emittance"], rtol=INTEGRAL_RTOL, atol=0.0)


OFFSET_DELTA = 1.0e-3
OFFSET_STEP = 0.05
OFFSET_INPUT = (1.0e-4, 2.0e-5, -5.0e-5, 1.0e-5, 0.0, OFFSET_DELTA)
OFFSET_FD_ATOL = 1.0e-7


def make_offset_lattice(module):
    """A lattice of elements with transverse and longitudinal offsets, to exercise every offset-drift path."""
    offsets = {"dx": 1.0e-4, "dy": -2.0e-4, "ds": 0.03}
    elements = [
        module.Quadrupole("qf", 0.3, 1.2, kick_x=1.0e-5, **offsets),
        module.Drift("d1", 0.4, **offsets),
        module.Sextupole("sx", 0.2, 8.0, **offsets),
        module.Dipole("b", 1.0, 0.1, k1=-0.5, **offsets),
        module.Steering("st", 0.1, kick_x=1.0e-5, dx=1.0e-4, dy=-2.0e-4),
    ]
    return module.Lattice("offsets", elements)


@pytest.mark.parametrize("backend", [pyegret, cppegret], ids=["pyegret", "cppegret"])
def test_lattice_with_offsets_is_consistent(backend):
    """The array map ends at the one-turn map, and the Jacobian is the derivative of the map (delta column aside)."""
    lattice = make_offset_lattice(backend)
    vec0 = np.array(OFFSET_INPUT)
    end = np.asarray(lattice.transfer(backend.Coordinate(vec0.copy()), None, None, OFFSET_STEP)[0].vector)
    cood_array = lattice.transfer_array(backend.Coordinate(vec0.copy()), None, None, OFFSET_STEP, True)[0]
    assert_close(np.asarray(cood_array.vector)[:, -1], end, 1.0e-12, "array end")
    tmat = np.asarray(lattice.transfer_matrix(backend.Coordinate(vec0.copy()), OFFSET_STEP))
    for column in range(IDX_DELTA):
        step = np.zeros(6)
        step[column] = 1.0e-7
        plus = lattice.transfer(backend.Coordinate(vec0 + step), None, None, OFFSET_STEP)[0].vector
        minus = lattice.transfer(backend.Coordinate(vec0 - step), None, None, OFFSET_STEP)[0].vector
        assert_close(
            tmat[:, column], (np.asarray(plus) - np.asarray(minus)) / 2.0e-7, OFFSET_FD_ATOL, f"column {column}"
        )


def test_lattice_with_offsets_parity():
    results = []
    for backend in (pyegret, cppegret):
        lattice = make_offset_lattice(backend)
        cood = lattice.transfer(backend.Coordinate(np.array(OFFSET_INPUT)), None, None, OFFSET_STEP)[0].vector
        tmat = lattice.transfer_matrix(backend.Coordinate(np.array(OFFSET_INPUT)), OFFSET_STEP)
        results.append((np.asarray(cood), np.asarray(tmat)))
    assert_close(results[0][0], results[1][0], 1.0e-12)
    assert_close(results[0][1], results[1][1], 1.0e-12)
