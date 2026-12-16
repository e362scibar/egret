# tests/test_sextupole_ci.py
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

"""CI checks for the Sextupole element (pytest counterpart of test_sextupole_parity.ipynb)."""

from __future__ import annotations

import numpy as np
import pytest

import egret.cpp as _cppegret
import egret.python as _pyegret
from _ci_helpers import canonical2_backend

# The suites below check the strict second-order maps, so their backends start with canonical2 tracking.
cppegret = canonical2_backend(_cppegret)
pyegret = canonical2_backend(_pyegret)

from _ci_helpers import (with_method, 
    METHODS, MULTIPOLE_ORDER, TRAJ_FD_ATOL_BY_ORDER, TRAJ_KICK_ATOL_BY_METHOD, TRAJ_KICK_ATOL_BY_ORDER,
    ALIGNMENT_CASES, aligned_reference, assert_close, drift_matrix, multipole_symplectic_residual,
    multipole_trajectory, numerical_jacobian,
)

LENGTH = 0.2
K2 = 10.0
SYMPLECTIC = ("symplectic1", "symplectic2", "symplectic4")
COORD = np.array([1.0e-3, 2.0e-4, -5.0e-4, 1.0e-4, 0.0, 3.0e-4])
DS = 0.05
KICKS = {"no kick": (0.0, 0.0), "dipole kick": (1.0e-4, -2.0e-4)}
STRENGTHS = {"focusing": 10.0, "defocusing": -10.0}


@pytest.fixture(params=[pyegret, cppegret], ids=["pyegret", "cppegret"])
def backend(request):
    return request.param


def analytic_strengths(x0: float, y0: float, k2: float):
    k0 = k2 * (0.5 * (x0**2 - y0**2) - 1.0j * x0 * y0)
    k1 = k2 * (x0 - 1.0j * y0)
    return k0, k1


def test_constructor_attributes_copy_and_setter(backend):
    sex = backend.Sextupole("S", LENGTH, K2, kick_x=1.0e-4, kick_y=-2.0e-4, tilt=0.1, dx=1.0e-3)
    assert_close(sex.length, LENGTH)
    assert_close(sex.k2, K2)
    assert_close(sex.kick_x, 1.0e-4)
    assert_close(sex.kick_y, -2.0e-4)
    assert_close(sex.tilt, 0.1)
    copied = sex.copy()
    copied.k2 = 3.0
    assert_close(sex.k2, K2, err_msg="original k2 changed by copy")
    assert_close(copied.k2, 3.0)


@pytest.mark.parametrize("x0, y0", [(1.0e-3, -5.0e-4), (-2.0e-3, 3.0e-3), (0.0, 0.0)])
def test_get_k_matches_analytic_strengths(backend, x0, y0):
    vector = np.array([x0, 0.0, y0, 0.0, 0.0, 0.0])
    k0, k1 = backend.Sextupole("S", LENGTH, K2).get_k(backend.Coordinate(vector.copy()))
    expected_k0, expected_k1 = analytic_strengths(x0, y0, K2)
    assert_close(k0, expected_k0, err_msg="k0")
    assert_close(k1, expected_k1, err_msg="k1")


@pytest.mark.parametrize("method", METHODS)
def test_zero_amplitude_is_a_drift(backend, method):
    tmat = with_method(backend.Sextupole("S", LENGTH, K2), method).transfer_matrix(backend.Coordinate(np.zeros(6)), DS)
    assert_close(tmat, drift_matrix(LENGTH), err_msg=method)


def test_zero_strength_is_a_drift_at_any_amplitude(backend):
    tmat = backend.Sextupole("S", LENGTH, 0.0).transfer_matrix(backend.Coordinate(COORD.copy()), DS)
    assert_close(tmat, drift_matrix(LENGTH))


@pytest.mark.parametrize("method", METHODS)
def test_transfer_matrix_parity_for_every_method(method):
    py = with_method(pyegret.Sextupole("S", LENGTH, K2), method).transfer_matrix(pyegret.Coordinate(COORD.copy()), DS)
    cpp = with_method(cppegret.Sextupole("S", LENGTH, K2), method).transfer_matrix(cppegret.Coordinate(COORD.copy()), DS)
    assert_close(cpp, py, err_msg=method)


@pytest.mark.parametrize("method", SYMPLECTIC)
def test_symplectic_integrators_give_symplectic_matrices(backend, method):
    tmat = with_method(backend.Sextupole("S", LENGTH, K2), method).transfer_matrix(backend.Coordinate(COORD.copy()), DS)
    assert multipole_symplectic_residual(tmat) < 1.0e-12


def test_midpoint_is_second_order(backend):
    # Halving the step size reduces the midpoint error by about 4 (second order); amplitude where the error is large.
    vector = np.array([1.0e-3, 2.0e-4, -5.0e-4, 1.0e-4, 0.0, 0.0])
    reference = with_method(backend.Sextupole("S", LENGTH, K2), "symplectic4").transfer_matrix(
        backend.Coordinate(vector.copy()), 1.0e-3)
    errors = [np.max(np.abs(with_method(backend.Sextupole("S", LENGTH, K2), "midpoint").transfer_matrix(
        backend.Coordinate(vector.copy()), ds) - reference)) for ds in (0.1, 0.05)]
    assert errors[0] / errors[1] > 3.0


def test_transfer_matrix_none_means_zero_amplitude(backend):
    tmat = backend.Sextupole("S", LENGTH, K2).transfer_matrix(None, DS)
    assert_close(tmat, drift_matrix(LENGTH))


def test_zero_length_is_identity(backend):
    cood, _, _ = backend.Sextupole("S", 0.0, K2).transfer(backend.Coordinate(COORD.copy()), None, None, DS)
    assert_close(cood.vector, COORD)


def test_backends_agree_on_coordinate_transfer():
    py, _, _ = pyegret.Sextupole("S", LENGTH, K2, kick_x=1.0e-4, tilt=0.3).transfer(
        pyegret.Coordinate(COORD.copy(), 0.25), None, None, DS)
    cpp, _, _ = cppegret.Sextupole("S", LENGTH, K2, kick_x=1.0e-4, tilt=0.3).transfer(
        cppegret.Coordinate(COORD.copy(), 0.25), None, None, DS)
    assert_close(cpp.vector, py.vector, err_msg="coordinate parity with kick and tilt")


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("kick_name", list(KICKS))
@pytest.mark.parametrize("strength_name", list(STRENGTHS))
def test_trajectory_checks(method, kick_name, strength_name):
    kick = KICKS[kick_name]
    order = MULTIPOLE_ORDER[method]
    data = {}
    for module in (pyegret, cppegret):
        elem = module.Sextupole("S", LENGTH, STRENGTHS[strength_name], kick_x=kick[0], kick_y=kick[1])
        data[module.__name__] = multipole_trajectory(module, elem, method)
        d = data[module.__name__]
        assert_close(d["end"], d["single"], atol=1.0e-9, err_msg=f"{module.__name__} array end vs transfer")
        assert_close(d["fd_x"], d["disp_x"], atol=TRAJ_FD_ATOL_BY_ORDER[order], err_msg=f"{module.__name__} fd x")
        assert_close(d["fd_y"], d["disp_y"], atol=TRAJ_FD_ATOL_BY_ORDER[order], err_msg=f"{module.__name__} fd y")
        if kick != (0.0, 0.0):
            expected = np.array([0.5 * LENGTH * kick[0], kick[0], 0.5 * LENGTH * kick[1], kick[1], 0.0, 0.0])
            atol = TRAJ_KICK_ATOL_BY_METHOD.get(method, TRAJ_KICK_ATOL_BY_ORDER[order])
            assert_close(d["zero"], expected, atol=atol, err_msg=f"{module.__name__} zero-amplitude kick response")
    assert_close(data["egret.cpp"]["vector"], data["egret.python"]["vector"], atol=1.0e-9, err_msg="trajectory parity")


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("dx, dy, ds", ALIGNMENT_CASES)
def test_alignment_matches_centred_element(backend, dx, dy, ds, method):
    """An element with offsets equals the centred element applied to the offset coordinate (same integrator)."""
    centred = backend.Sextupole("S", LENGTH, K2)

    def centred_map(vec: np.ndarray) -> np.ndarray:
        return with_method(centred, method).transfer(backend.Coordinate(vec.copy()), None, None, DS)[0].vector

    aligned = backend.Sextupole("S", LENGTH, K2, dx=dx, dy=dy, ds=ds)
    cood, _, _ = with_method(aligned, method).transfer(backend.Coordinate(COORD.copy()), None, None, DS)
    assert_close(cood.vector, aligned_reference(centred_map, COORD, dx, dy, ds), atol=1.0e-9,
                 err_msg=f"{method} dx={dx} dy={dy} ds={ds}")


def test_fine_step_jacobian_matches_finite_difference_of_the_map(backend):
    elem = backend.Sextupole("S", LENGTH, K2)
    vector = np.array([2.0e-3, 1.0e-4, -1.0e-3, 2.0e-4, 0.0, 0.0])

    def end_vector(vec: np.ndarray) -> np.ndarray:
        return with_method(elem, "symplectic4").transfer(backend.Coordinate(vec.copy()), None, None, 0.01)[0].vector

    tmat = with_method(elem, "symplectic4").transfer_matrix(backend.Coordinate(vector.copy()), 0.01)
    assert_close(tmat, numerical_jacobian(end_vector, vector), atol=1.0e-8)


@pytest.mark.parametrize("dx, dy", [(1.0e-3, 0.0), (1.0e-4, 2.0e-4), (-5.0e-4, 8.0e-4)])
def test_jacobian_with_alignment_offset_matches_finite_difference(backend, dx, dy):
    """The transfer matrix of an offset magnet is the Jacobian of the lab-frame map (offset feed-down included)."""
    elem = backend.Sextupole("S", LENGTH, K2, kick_x=1.0e-5, tilt=0.2, dx=dx, dy=dy)
    vector = np.array([2.0e-3, 1.0e-4, -1.0e-3, 2.0e-4, 0.0, 0.0])

    def end_vector(vec: np.ndarray) -> np.ndarray:
        return with_method(elem, "symplectic4").transfer(backend.Coordinate(vec.copy()), None, None, 0.01)[0].vector

    tmat = with_method(elem, "symplectic4").transfer_matrix(backend.Coordinate(vector.copy()), 0.01)
    assert_close(tmat, numerical_jacobian(end_vector, vector), atol=1.0e-8)


def test_offset_jacobian_parity():
    kwargs = dict(kick_x=1.0e-5, tilt=0.2, dx=1.0e-4, dy=2.0e-4)
    py = pyegret.Sextupole("S", LENGTH, K2, **kwargs).transfer_matrix(pyegret.Coordinate(COORD.copy()), DS)
    cpp = cppegret.Sextupole("S", LENGTH, K2, **kwargs).transfer_matrix(cppegret.Coordinate(COORD.copy()), DS)
    assert_close(cpp, py, atol=1.0e-12)


@pytest.mark.parametrize("method", METHODS)
def test_longitudinal_variables_pass_through(backend, method):
    vector = COORD.copy()
    vector[4] = 0.01
    cood, _, _ = with_method(backend.Sextupole("S", LENGTH, K2), method).transfer(backend.Coordinate(vector.copy()), None, None, DS)
    assert_close(cood.vector[4:], vector[4:], err_msg=method)


@pytest.mark.parametrize("method", METHODS)
def test_force_does_not_depend_on_delta(backend, method):
    elem = backend.Sextupole("S", LENGTH, K2, kick_x=1.0e-4)
    on_momentum = COORD.copy()
    on_momentum[5] = 0.0
    off_momentum = COORD.copy()
    off_momentum[5] = 1.0e-2
    a, _, _ = with_method(elem, method).transfer(backend.Coordinate(on_momentum), None, None, DS)
    b, _, _ = with_method(elem, method).transfer(backend.Coordinate(off_momentum), None, None, DS)
    assert_close(a.vector[:5], b.vector[:5], err_msg=method)
    assert_close(with_method(elem, method).dispersion(backend.Coordinate(COORD.copy()), DS), np.zeros(6), err_msg=method)
