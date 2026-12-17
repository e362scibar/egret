# tests/test_geometric_partial_ci.py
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

"""Partial elements (partial_element_from_s and the *_from_s methods) under the geometric tracking method.

A partial element starts at the longitudinal position s inside an element. Tracking the whole element must equal
tracking the first s meters and then the partial element: the coordinate at s is read from transfer_array, and the
transfer matrix of the whole element is the product of the partial matrix and the matrix up to s.
"""

from __future__ import annotations

import numpy as np
import pytest

import egret.cpp as _cppegret
import egret.python as _pyegret
from _ci_helpers import GEOMETRIC, assert_close, tracking_backend
from _geometric_cases import ARRAY_STEP, CASE_BUILDERS, DELTAS, OFFSETS, build_case
from test_geometric_v033_ci import canonical_input

BACKENDS = [tracking_backend(_pyegret, GEOMETRIC), tracking_backend(_cppegret, GEOMETRIC)]
BACKEND_IDS = ["pyegret", "cppegret"]
GRID_INDEX = 1  # the partial element starts at the second point of the array grid
ATOL = 1.0e-12
# A quadrupole with a gradient and a kick realizes the kick as a shifted magnetic center of the whole element (the v0.3.3
# model), which has no counterpart for a part of the element: the partial element is only an approximation
CENTER_SHIFT_CASES = ("quad_tilt_kick", "quad_offset")
CASES = [name for name in CASE_BUILDERS if name not in CENTER_SHIFT_CASES]


@pytest.fixture(params=BACKENDS, ids=BACKEND_IDS)
def backend(request):
    return request.param


@pytest.mark.parametrize("delta", DELTAS)
@pytest.mark.parametrize("name", CASES)
def test_partial_element_continues_the_whole_element(backend, name, delta):
    elem = build_case(name, backend)
    cood0 = backend.Coordinate(canonical_input(delta))
    cood_array, _, _ = elem.transfer_array(cood0, None, None, ARRAY_STEP, True)
    tmat_array, s_array = elem.transfer_matrix_array(cood0, ARRAY_STEP, True)
    s = float(s_array[GRID_INDEX])
    cood_s = backend.Coordinate(np.asarray(cood_array.vector)[:, GRID_INDEX].copy())

    whole = elem.transfer(cood0, None, None, ARRAY_STEP)[0]
    rest = elem.transfer_from_s(s, cood_s, None, None, ARRAY_STEP)[0]
    assert_close(rest.vector, whole.vector, ATOL, f"{name} transfer_from_s")

    tmat_rest = np.asarray(elem.transfer_matrix_from_s(s, cood_s, ARRAY_STEP))
    tmat_whole = np.asarray(elem.transfer_matrix(cood0, ARRAY_STEP))
    assert_close(tmat_rest @ np.asarray(tmat_array)[GRID_INDEX], tmat_whole, ATOL, f"{name} transfer_matrix_from_s")


@pytest.mark.parametrize("name", CASES)
def test_partial_element_keeps_the_tracking_method(backend, name):
    elem = build_case(name, backend)
    elem.set_beam_energy(6.0e9)
    part = elem.partial_element_from_s(0.1)
    assert part.tracking_method == GEOMETRIC
    assert part.beam_energy == 6.0e9
    assert part.integration_method == elem.integration_method
    assert part.length == pytest.approx(elem.length - 0.1)


KICK_X = 1.0e-4
KICK_Y = -2.0e-4
PARTIAL_START = 0.1
KICK_ELEMENTS = {
    "steering": lambda m: m.Steering("e", 0.3, KICK_X, KICK_Y),
    "quadrupole": lambda m: m.Quadrupole("e", 0.5, 2.3, kick_x=KICK_X, kick_y=KICK_Y),
    "quadrupole_zero_gradient": lambda m: m.Quadrupole("e", 0.5, 0.0, kick_x=KICK_X, kick_y=KICK_Y),
    "sextupole": lambda m: m.Sextupole("e", 0.3, 40.0, kick_x=KICK_X, kick_y=KICK_Y),
}
ALL_BACKENDS = [_pyegret, _cppegret]


@pytest.mark.parametrize("module", ALL_BACKENDS, ids=BACKEND_IDS)
@pytest.mark.parametrize("name", KICK_ELEMENTS)
def test_partial_element_scales_the_total_kick(module, name):
    """The kick is the total angle of the magnet, so a part of the magnet carries the same fraction of it."""
    elem = KICK_ELEMENTS[name](module)
    part = elem.partial_element_from_s(PARTIAL_START)
    ratio = (elem.length - PARTIAL_START) / elem.length
    assert part.kick_x == pytest.approx(KICK_X * ratio, rel=1.0e-12)
    assert part.kick_y == pytest.approx(KICK_Y * ratio, rel=1.0e-12)
    assert elem.kick_x == KICK_X  # the original is untouched


@pytest.mark.parametrize("module", ALL_BACKENDS, ids=BACKEND_IDS)
@pytest.mark.parametrize("method", ["canonical2", "canonical_rigor"])
# The kick of a quadrupole with a gradient is realized by a shifted magnetic center (a constant force) of the whole
# element, so a part of it is only an approximation of the rest of the whole element
@pytest.mark.parametrize("name", [name for name in KICK_ELEMENTS if name != "quadrupole"])
def test_partial_element_continues_the_whole_element_canonical(module, name, method):
    elem = KICK_ELEMENTS[name](tracking_backend(module, method))
    cood0 = module.Coordinate(canonical_input(0.0))
    cood_array, _, _ = elem.transfer_array(cood0, None, None, ARRAY_STEP, True)
    cood_s = module.Coordinate(np.asarray(cood_array.vector)[:, GRID_INDEX].copy())
    whole = elem.transfer(cood0, None, None, ARRAY_STEP)[0]
    rest = elem.transfer_from_s(ARRAY_STEP, cood_s, None, None, ARRAY_STEP)[0]
    assert_close(rest.vector, whole.vector, ATOL, f"{name} {method}")


# Offset elements without a kick (a quadrupole kick is a magnetic-center shift, see CENTER_SHIFT_CASES)
OFFSET_ELEMENTS = {
    "quadrupole_offset": lambda m: m.Quadrupole("e", 0.5, 2.3, **OFFSETS),
    "sextupole_offset": lambda m: m.Sextupole("e", 0.3, 40.0, **OFFSETS),
}


@pytest.mark.parametrize("delta", DELTAS)
@pytest.mark.parametrize("name", OFFSET_ELEMENTS)
def test_partial_element_continues_the_offset_element(backend, name, delta):
    """The longitudinal offset ds is applied once around the partial element, as around the whole element."""
    elem = OFFSET_ELEMENTS[name](backend)
    cood0 = backend.Coordinate(canonical_input(delta))
    cood_array, _, _ = elem.transfer_array(cood0, None, None, ARRAY_STEP, True)
    tmat_array, s_array = elem.transfer_matrix_array(cood0, ARRAY_STEP, True)
    cood_s = backend.Coordinate(np.asarray(cood_array.vector)[:, GRID_INDEX].copy())
    whole = elem.transfer(cood0, None, None, ARRAY_STEP)[0]
    rest = elem.transfer_from_s(float(s_array[GRID_INDEX]), cood_s, None, None, ARRAY_STEP)[0]
    assert_close(rest.vector, whole.vector, ATOL, f"{name} transfer_from_s")
    tmat_rest = np.asarray(elem.transfer_matrix_from_s(float(s_array[GRID_INDEX]), cood_s, ARRAY_STEP))
    assert_close(
        tmat_rest @ np.asarray(tmat_array)[GRID_INDEX],
        np.asarray(elem.transfer_matrix(cood0, ARRAY_STEP)),
        ATOL,
        f"{name} transfer_matrix_from_s",
    )


@pytest.mark.parametrize("name", ["dipole_offset", *OFFSET_ELEMENTS])
def test_longitudinal_offset_changes_the_partial_result(backend, name):
    """Guards the offset tests above: dropping ds must change the result (not for a drift, which commutes with ds)."""
    builders = {**CASE_BUILDERS, **OFFSET_ELEMENTS}
    shifted = builders[name](backend) if name in OFFSET_ELEMENTS else build_case(name, backend)
    plain = shifted.copy()
    plain.ds = 0.0
    cood = backend.Coordinate(canonical_input(DELTAS[1]))
    start = 0.1
    out_shifted = shifted.transfer_from_s(start, cood, None, None, ARRAY_STEP)[0].vector
    out_plain = plain.transfer_from_s(start, cood, None, None, ARRAY_STEP)[0].vector
    assert np.max(np.abs(np.asarray(out_shifted) - np.asarray(out_plain))) > 1.0e-9
