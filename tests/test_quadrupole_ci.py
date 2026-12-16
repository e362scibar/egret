# tests/test_quadrupole_ci.py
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

"""CI checks for the Quadrupole element (pytest counterpart of test_quadrupole_parity.ipynb).

The quadrupole is the exact flow of the strict second-order Hamiltonian H = (px^2 + py^2) / 2 + k1 (x^2 - y^2) / 2,
rotated by the tilt: it has no chromaticity and leaves z unchanged. The steering kick is a constant force realized by a
fixed offset of the magnetic center.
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

from _ci_helpers import (with_method, ALIGNMENT_CASES, METHODS, SYMPLECTIC_J6, aligned_matrix, aligned_reference, assert_close,
                         drift_matrix, linear_magnet_reference, numerical_jacobian, rotation_2d)

LENGTH = 0.5
K1 = 1.2
COORD = np.array([1.0e-3, 2.0e-4, -5.0e-4, 1.0e-4, -0.02, 3.0e-4])  # x, px, y, py, z, delta
S0 = 0.25
DS = 0.1
TILTS = (0.0, 0.3, np.pi / 4)
DELTAS = (0.0, 0.02, -0.03)
JACOBIAN_ATOL = 1.0e-7
ODE_COMPARE_ATOL = 1.0e-12
ZERO_VECTOR = np.zeros(6)


@pytest.fixture(params=[pyegret, cppegret], ids=["pyegret", "cppegret"])
def backend(request):
    return request.param


def with_delta(delta: float, vector: np.ndarray = COORD) -> np.ndarray:
    out = vector.copy()
    out[5] = delta
    return out


def reference_map(positions, k1: float, vector: np.ndarray, tilt: float = 0.0, force=(0.0, 0.0)) -> np.ndarray:
    """Direct integration of a (tilted) quadrupole with a constant force given in the lab frame."""
    rot = rotation_2d(tilt)
    kmat = rot.T @ np.diag([k1, -k1]) @ rot
    return linear_magnet_reference(vector, positions, kmat, lambda d: np.asarray(force, dtype=float), np.zeros(2))


def canonical_plane(length: float, k: float) -> np.ndarray:
    """2x2 map of (x, px) of x'' = -k x. At delta = 0 it equals the v0.3.3 map in (x, x')."""
    if k == 0.0:
        return np.array([[1.0, length], [0.0, 1.0]])
    if k > 0.0:
        root = np.sqrt(k)
        return np.array([[np.cos(root * length), np.sin(root * length) / root],
                         [-root * np.sin(root * length), np.cos(root * length)]])
    root = np.sqrt(-k)
    return np.array([[np.cosh(root * length), np.sinh(root * length) / root],
                     [root * np.sinh(root * length), np.cosh(root * length)]])


def test_constructor_attributes_copy_and_setter(backend):
    quad = backend.Quadrupole("Q", LENGTH, K1, tilt=0.13)
    assert_close(quad.length, LENGTH)
    assert_close(quad.k1, K1)
    assert_close(quad.tilt, 0.13)
    copied = quad.copy()
    copied.k1 = 3.0
    assert_close(quad.k1, K1, err_msg="original k1 changed by copy")
    assert_close(copied.k1, 3.0)


@pytest.mark.parametrize("k1", [K1, -K1, 0.0])
@pytest.mark.parametrize("delta", DELTAS)
@pytest.mark.parametrize("method", METHODS)
def test_transverse_block_is_the_analytic_map_without_chromaticity(backend, k1, delta, method):
    tmat = with_method(backend.Quadrupole("Q", LENGTH, k1), method).transfer_matrix(backend.Coordinate(ZERO_VECTOR.copy() + [0, 0, 0, 0, 0, delta], 0.0), DS)
    assert_close(tmat[0:2, 0:2], canonical_plane(LENGTH, k1), atol=1.0e-12, err_msg=f"x k1={k1} {method}")
    assert_close(tmat[2:4, 2:4], canonical_plane(LENGTH, -k1), atol=1.0e-12, err_msg=f"y k1={k1} {method}")
    assert_close(tmat[0:2, 2:4], 0.0)
    assert_close(tmat[2:4, 0:2], 0.0)


@pytest.mark.parametrize("tilt", TILTS)
@pytest.mark.parametrize("delta", DELTAS)
@pytest.mark.parametrize("k1", [K1, -K1])
def test_map_matches_direct_integration(backend, k1, delta, tilt):
    vector = with_delta(delta)
    quad = backend.Quadrupole("Q", LENGTH, k1, tilt=tilt)
    assert_close(quad.map_vector(vector.copy(), DS), reference_map(LENGTH, k1, vector, tilt)[:, 0], atol=ODE_COMPARE_ATOL)


def test_tilt_pi_is_identical_and_pi_over_two_swaps_planes(backend):
    plain = backend.Quadrupole("Q", LENGTH, K1).map_vector(COORD.copy(), DS)
    assert_close(backend.Quadrupole("Q", LENGTH, K1, tilt=np.pi).map_vector(COORD.copy(), DS), plain, atol=1.0e-12)
    swapped = backend.Quadrupole("Q", LENGTH, -K1, tilt=np.pi / 2).map_vector(COORD.copy(), DS)
    assert_close(swapped, reference_map(LENGTH, -K1, COORD, np.pi / 2)[:, 0], atol=ODE_COMPARE_ATOL)


@pytest.mark.parametrize("tilt", TILTS)
@pytest.mark.parametrize("k1", [K1, -K1])
def test_transfer_matrix_is_the_symplectic_jacobian_of_the_map(backend, k1, tilt):
    quad = backend.Quadrupole("Q", LENGTH, k1, tilt=tilt, kick_x=1.0e-4, kick_y=-2.0e-4)
    tmat = quad.transfer_matrix(backend.Coordinate(COORD.copy(), S0), DS)
    assert_close(tmat, numerical_jacobian(lambda vec: quad.map_vector(vec, DS), COORD), atol=JACOBIAN_ATOL)
    assert_close(tmat.T @ SYMPLECTIC_J6 @ tmat, SYMPLECTIC_J6, atol=1.0e-12)


def test_matrix_without_coordinate_is_the_zero_vector_jacobian(backend):
    quad = backend.Quadrupole("Q", LENGTH, K1)
    assert_close(quad.transfer_matrix(), quad.transfer_matrix(backend.Coordinate(ZERO_VECTOR.copy(), 0.0)))


def test_matrix_array_and_map_array_follow_the_map(backend):
    quad = backend.Quadrupole("Q", LENGTH, K1, tilt=0.3)
    arr, s = quad.transfer_matrix_array(backend.Coordinate(COORD.copy(), S0), ds=DS, endpoint=True)
    arr = np.asarray(arr)
    assert arr.shape == (len(s), 6, 6)
    assert_close(arr[-1], quad.transfer_matrix(backend.Coordinate(COORD.copy(), S0), DS))
    vectors = np.asarray(quad.map_vector_array(COORD.copy(), DS, True))
    assert vectors.shape == (6, len(s))
    assert_close(vectors, reference_map(s, K1, COORD, 0.3), atol=ODE_COMPARE_ATOL)


@pytest.mark.parametrize("tilt", [0.0, 0.3])
@pytest.mark.parametrize("delta", DELTAS)
def test_dispersion_is_momentum_derivative_of_the_map(backend, delta, tilt):
    vector = with_delta(delta)
    quad = backend.Quadrupole("Q", LENGTH, K1, tilt=tilt, kick_x=1.0e-4)
    step = 1.0e-6
    expected = (quad.map_vector(with_delta(delta + step), DS) - quad.map_vector(with_delta(delta - step), DS)) / (2.0 * step)
    actual = quad.dispersion(backend.Coordinate(vector.copy(), S0), DS)
    assert_close(actual[:5], expected[:5], atol=1.0e-8, err_msg=f"delta={delta} tilt={tilt}")
    assert_close(actual[5], 0.0)


def test_coordinate_transfer_keeps_s_and_delta_and_matches_parity(backend):
    cood, _, _ = backend.Quadrupole("Q", LENGTH, K1, dx=1.0e-3).transfer(backend.Coordinate(COORD.copy(), S0), None, None, DS)
    assert_close(cood.s, S0 + LENGTH)
    assert_close(cood.delta, COORD[5])
    py, _, _ = pyegret.Quadrupole("Q", LENGTH, K1, dx=1.0e-3).transfer(pyegret.Coordinate(COORD.copy(), S0), None, None, DS)
    cpp, _, _ = cppegret.Quadrupole("Q", LENGTH, K1, dx=1.0e-3).transfer(cppegret.Coordinate(COORD.copy(), S0), None, None, DS)
    assert_close(cpp.vector, py.vector, err_msg="coordinate parity")


def test_envelope_and_dispersion_transfer_parity():
    cov = np.diag([5.0, 1.0 / 5.0, 3.0, 1.0 / 3.0])
    disp = np.array([2.0e-4, -1.0e-4, 5.0e-5, 1.0e-4, 0.0, 0.0])
    py_env, py_disp = pyegret.Quadrupole("Q", LENGTH, K1).transfer(
        pyegret.Coordinate(COORD.copy(), S0), pyegret.Envelope(cov=cov.copy(), s=S0), pyegret.Dispersion(disp.copy(), S0))[1:]
    cpp_env, cpp_disp = cppegret.Quadrupole("Q", LENGTH, K1).transfer(
        cppegret.Coordinate(COORD.copy(), S0), cppegret.Envelope(cov=cov.copy(), s=S0), cppegret.Dispersion(disp.copy(), S0))[1:]
    assert_close(cpp_env.cov, py_env.cov, err_msg="envelope parity")
    assert_close(cpp_disp.vector, py_disp.vector, err_msg="dispersion parity")


def test_quadrupole_does_not_change_z_or_delta(backend):
    out = backend.Quadrupole("Q", LENGTH, K1, tilt=0.3, kick_x=1.0e-4).map_vector(COORD.copy(), DS)
    assert_close(out[4:], COORD[4:])


def test_zero_length_is_identity(backend):
    cood, _, _ = backend.Quadrupole("Q", 0.0, K1).transfer(backend.Coordinate(COORD.copy(), S0), None, None, DS)
    assert_close(cood.vector, COORD)


def test_kick_does_not_change_the_linear_block(backend):
    plain = backend.Quadrupole("Q", LENGTH, K1).transfer_matrix(backend.Coordinate(ZERO_VECTOR.copy(), 0.0), DS)
    kicked = backend.Quadrupole("Q", LENGTH, K1, kick_x=1.0e-4, kick_y=-2.0e-4).transfer_matrix(
        backend.Coordinate(ZERO_VECTOR.copy(), 0.0), DS)
    assert_close(kicked[:4, :4], plain[:4, :4])


@pytest.mark.parametrize("tilt", TILTS)
@pytest.mark.parametrize("k1", [K1, -K1, 0.0])
def test_kick_is_realized_on_axis_at_reference_momentum(backend, k1, tilt):
    kick_x, kick_y = 1.0e-4, -2.0e-4
    out = backend.Quadrupole("Q", LENGTH, k1, tilt=tilt, kick_x=kick_x, kick_y=kick_y).map_vector(ZERO_VECTOR.copy(), DS)
    assert_close(out[[1, 3]], [kick_x, kick_y], atol=1.0e-14, err_msg=f"k1={k1} tilt={tilt}")


def test_zero_gradient_kick_is_a_steering_kick(backend):
    kick_x, kick_y = 1.0e-4, -2.0e-4
    quad = backend.Quadrupole("Q", LENGTH, 0.0, kick_x=kick_x, kick_y=kick_y)
    steering = backend.Steering("S", LENGTH, kick_x, kick_y)
    assert_close(quad.map_vector(COORD.copy(), DS), steering.map_vector(COORD.copy(), DS))


def test_kick_properties_and_set_steering(backend):
    quad = backend.Quadrupole("Q", LENGTH, K1, kick_x=1.0e-4)
    assert_close(quad.kick_x, 1.0e-4)
    quad.set_steering(kick_y=5.0e-4)
    assert_close(quad.kick_x, 1.0e-4, err_msg="set_steering with None left kick_x unchanged")
    assert_close(quad.kick_y, 5.0e-4)


def test_backends_agree_on_kicked_transfer():
    py, _, _ = pyegret.Quadrupole("Q", LENGTH, K1, tilt=0.4, kick_x=1.0e-4, kick_y=-2.0e-4).transfer(
        pyegret.Coordinate(COORD.copy(), S0), None, None, DS)
    cpp, _, _ = cppegret.Quadrupole("Q", LENGTH, K1, tilt=0.4, kick_x=1.0e-4, kick_y=-2.0e-4).transfer(
        cppegret.Coordinate(COORD.copy(), S0), None, None, DS)
    assert_close(cpp.vector, py.vector, err_msg="kicked coordinate parity")


@pytest.mark.parametrize("dx, dy, ds", ALIGNMENT_CASES)
def test_alignment_matches_the_centred_map(backend, dx, dy, ds):
    centred = backend.Quadrupole("Q", LENGTH, K1)
    cood, _, _ = backend.Quadrupole("Q", LENGTH, K1, dx=dx, dy=dy, ds=ds).transfer(backend.Coordinate(COORD.copy(), S0), None, None, DS)
    expected = aligned_reference(lambda vec: centred.map_vector(vec, DS), COORD, dx, dy, ds)
    assert_close(cood.vector, expected, err_msg=f"dx={dx} dy={dy} ds={ds}")


@pytest.mark.parametrize("dx, dy, ds", ALIGNMENT_CASES)
def test_alignment_envelope_follows_conjugated_map(backend, dx, dy, ds):
    """The envelope is transported by the transverse matrix with the longitudinal offset."""
    cov = np.diag([5.0, 1.0 / 5.0, 3.0, 1.0 / 3.0])
    _, env, _ = backend.Quadrupole("Q", LENGTH, K1, dx=dx, dy=dy, ds=ds).transfer(
        backend.Coordinate(ZERO_VECTOR.copy(), S0), backend.Envelope(cov=cov.copy(), s=S0), None, DS)
    centred = backend.Quadrupole("Q", LENGTH, K1).transfer_matrix(backend.Coordinate(ZERO_VECTOR.copy(), 0.0), DS)
    tmat = aligned_matrix(centred, ds)[:4, :4]
    assert_close(env.cov, tmat @ cov @ tmat.T, atol=1.0e-10, err_msg=f"ds={ds}")


@pytest.mark.parametrize("tilt", [0.0, 0.3])
@pytest.mark.parametrize("kick", [(0.0, 0.0), (1.0e-4, -2.0e-4)])
def test_parity_of_matrix_arrays_and_dispersion_arrays(tilt, kick):
    py = pyegret.Quadrupole("Q", LENGTH, K1, tilt=tilt, kick_x=kick[0], kick_y=kick[1])
    cpp = cppegret.Quadrupole("Q", LENGTH, K1, tilt=tilt, kick_x=kick[0], kick_y=kick[1])
    py_arr, py_s = py.transfer_matrix_array(pyegret.Coordinate(COORD.copy(), S0), DS, True)
    cpp_arr, cpp_s = cpp.transfer_matrix_array(cppegret.Coordinate(COORD.copy(), S0), DS, True)
    assert_close(cpp_s, py_s)
    assert_close(cpp_arr, py_arr)
    py_disp, _ = py.dispersion_array(pyegret.Coordinate(COORD.copy(), S0), DS, True)
    cpp_disp, _ = cpp.dispersion_array(cppegret.Coordinate(COORD.copy(), S0), DS, True)
    assert_close(cpp_disp, py_disp)
