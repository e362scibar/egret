# tests/test_regression_v033_ci.py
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

"""Regression of the 6D elements against v0.3.3 (geometric 4D) results at delta = 0.

The reference values were generated with egret v0.3.3 (symplectic4, ds = 0.05) for the input below. At delta = 0 the
canonical momenta equal the geometric slopes, so the transverse vector and the 4x4 transfer matrix must be unchanged.
"""

from __future__ import annotations

import numpy as np
import pytest

import egret.cpp as _cppegret
import egret.python as _pyegret
from _ci_helpers import canonical2_backend

# The suites below check the strict second-order maps, so their backends start with canonical2 tracking.
cppegret = canonical2_backend(_cppegret)
pyegret = canonical2_backend(_pyegret)

from _ci_helpers import with_method

from _ci_helpers import assert_close

STEP = 0.05
INPUT_VECTOR = np.array([1.0e-3, 2.0e-4, -5.0e-4, 1.0e-4, 0.0, 0.0])
TRANSVERSE = slice(0, 4)

REGRESSION_CASES = {
    "drift": (
        [0.00114, 0.0002, -0.00043, 0.0001],
        [
            [1.0, 0.7, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.7],
            [0.0, 0.0, 0.0, 1.0],
        ],
    ),
    "steering": (
        [0.001075, 0.0003, -0.0005, -0.0001],
        [
            [1.0, 0.3, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.3],
            [0.0, 0.0, 0.0, 1.0],
        ],
    ),
    "quad_tilt_kick": (
        [0.0009718788458314168, -0.0002769285607351298, -0.000786918929608375, -0.001289498309661423],
        [
            [0.7762768270179624, 0.4618148567137338, -0.1624838095310572, -0.02706643481733071],
            [-0.8414995970897261, 0.7762768270179624, -0.651128103808219, -0.1624838095310572],
            [-0.1624838095310572, -0.02706643481733067, 1.251280678732676, 0.5409406528624257],
            [-0.6511281038082188, -0.1624838095310572, 1.062003023640521, 1.251280678732676],
        ],
    ),
    "quad_defocus": (
        [0.001411405467455122, 0.00152372911148704, -0.0003176631246499667, 0.0005940600308441272],
        [
            [1.301542810995297, 0.5493132822991221, 0.0, 0.0],
            [1.263420549287981, 1.301542810995297, 0.0, 0.0],
            [0.0, 0.0, 0.7260146947553409, 0.4534422272770375],
            [0.0, 0.0, -1.042917122737186, 0.7260146947553409],
        ],
    ),
    "dipole_cf": (
        [0.001815978717425159, 0.001269859165135186, -0.000167637398555185, 0.0004066059416978003],
        [
            [1.534570089948874, 1.407043137381423, 0.0, 0.0],
            [0.9629451471454111, 1.534570089948874, 0.0, 0.0],
            [0.0, 0.0, 0.5369388306167285, 1.008320167531793],
            [0.0, 0.0, -0.705824117272255, 0.5369388306167285],
        ],
    ),
    "sextupole": (
        [0.001074275269709362, 0.0002949863523015024, -0.0004709018086884096, 9.397611143768888e-05],
        [
            [0.9981604095717594, 0.2998138713706818, -0.0008822561878832634, -8.734787891966848e-05],
            [-0.01240774916449722, 0.9981158547472404, -0.005823366966710582, -0.000864796628175023],
            [-0.0008822843135244002, -8.734930377201871e-05, 1.001840987502295, 0.3001862132211325],
            [-0.005823843308012168, -0.0008648256239978133, 0.01242656197431054, 1.001885569456902],
        ],
    ),
    "octupole": (
        [0.001047362138640102, 0.0001146549336376598, -0.0004921315761312437, -4.805332184482317e-05],
        [
            [0.9814613431193798, 0.2981426122174112, -0.01277235990292043, -0.001277259289565869],
            [-0.1230335989282712, 0.9814589924884045, -0.08515230124028882, -0.01277305132175489],
            [-0.01277236862851909, -0.001277259636265784, 1.018708653453338, 0.3018675882357222],
            [-0.08515241667248424, -0.01277305645053413, 0.1253003591273728, 1.018711025233901],
        ],
    ),
}


BUILDERS = {
    "drift": lambda m: m.Drift("e", 0.7),
    "steering": lambda m: m.Steering("e", 0.3, 1.0e-4, -2.0e-4),
    "quad_tilt_kick": lambda m: m.Quadrupole("e", 0.5, 2.3, tilt=0.3, kick_x=1.0e-4, kick_y=-2.0e-4),
    "quad_defocus": lambda m: m.Quadrupole("e", 0.5, -2.3),
    "dipole_cf": lambda m: m.Dipole("e", 1.2, 0.15, k1=-0.7),
    "sextupole": lambda m: m.Sextupole("e", 0.3, 40.0, kick_x=1.0e-4),
    "octupole": lambda m: m.Octupole("e", 0.3, 3.0e3, k1=0.5, tilt_quad=0.3),
}


@pytest.fixture(params=[pyegret, cppegret], ids=["pyegret", "cppegret"])
def backend(request):
    return request.param


@pytest.mark.parametrize("name", list(REGRESSION_CASES))
def test_transverse_vector_and_matrix_match_v033(backend, name):
    expected_vector, expected_matrix = REGRESSION_CASES[name]
    elem = BUILDERS[name](backend)
    cood, _, _ = with_method(elem, "symplectic4").transfer(backend.Coordinate(INPUT_VECTOR.copy()), None, None, STEP)
    tmat = with_method(elem, "symplectic4").transfer_matrix(backend.Coordinate(INPUT_VECTOR.copy()), STEP)
    assert_close(cood.vector[TRANSVERSE], expected_vector, atol=1.0e-12, err_msg=f"{name} vector")
    assert_close(tmat[TRANSVERSE, TRANSVERSE], np.array(expected_matrix), atol=1.0e-12, err_msg=f"{name} matrix")
