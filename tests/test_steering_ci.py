# tests/test_steering_ci.py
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

"""CI checks for the Steering element (pytest counterpart of test_steering_parity.ipynb).

The steering magnet is a uniform transverse kick over its length: H = (px^2 + py^2) / 2 - (kx x + ky y) / L.
The kick is a canonical momentum kick, so the geometric kick angle scales as 1 / (1 + delta).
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

from _ci_helpers import (with_method, METHODS, SYMPLECTIC_J6, assert_close, drift_matrix, numerical_jacobian)

LENGTH = 1.0
KICK_X = 1.0e-4
KICK_Y = -2.0e-4
COORD = np.array([1.0e-3, 2.0e-4, -5.0e-4, 1.0e-4, -0.02, 3.0e-4])  # x, px, y, py, z, delta
S0 = 0.25
COV = np.zeros((4, 4))
COV[0:2, 0:2] = np.array([[5.0, -0.3], [-0.3, 1.09 / 5.0]])
COV[2:4, 2:4] = np.array([[3.0, 0.1], [0.1, 1.01 / 3.0]])


@pytest.fixture(params=[pyegret, cppegret], ids=["pyegret", "cppegret"])
def backend(request):
    return request.param


def coordinate(module, vector: np.ndarray = COORD, s: float = S0):
    return module.Coordinate(vector.copy(), s)


def tilted_kick(kick_x: float, kick_y: float, tilt: float = 0.0) -> np.ndarray:
    c, s = np.cos(tilt), np.sin(tilt)
    return np.array([[c, -s], [s, c]]) @ np.array([kick_x, kick_y])


def reference_map(length: float, vector: np.ndarray, s: float, kick_x: float, kick_y: float, tilt: float = 0.0) -> np.ndarray:
    """Analytic exit vector at position s of a magnet of the given length (uniform canonical kick)."""
    x, px, y, py, z, delta = vector
    kx, ky = tilted_kick(kick_x, kick_y, tilt)
    u = s / length if length > 0.0 else 1.0
    return np.array([x + px * s + 0.5 * kx * s * u, px + kx * u,
                     y + py * s + 0.5 * ky * s * u, py + ky * u, z, delta])


def test_constructor_attributes_copy_and_kick_setters(backend):
    st = backend.Steering("S", LENGTH, KICK_X, KICK_Y, tilt=0.1)
    assert_close(st.kick_x, KICK_X)
    assert_close(st.kick_y, KICK_Y)
    assert_close(np.asarray(st.kick), [KICK_X, KICK_Y])
    copied = st.copy()
    copied.kick_x = 5.0e-4
    assert_close(st.kick_x, KICK_X, err_msg="original kick changed by copy")


def test_kick_tuple_assignment(backend):
    st = backend.Steering("S", LENGTH)
    st.kick = (4.0e-4, -3.0e-4)
    assert_close(np.asarray(st.kick), [4.0e-4, -3.0e-4])


def test_set_steering_updates_only_given_components(backend):
    st = backend.Steering("S", LENGTH, KICK_X, KICK_Y)
    st.set_steering(kick_y=5.0e-4)
    assert_close(np.asarray(st.kick), [KICK_X, 5.0e-4])


@pytest.mark.parametrize("method", METHODS)
def test_transfer_matrix_is_the_drift_matrix(backend, method):
    """The strict second-order map is linear plus a constant kick, so its Jacobian is the drift matrix."""
    tmat = with_method(backend.Steering("S", LENGTH, KICK_X, KICK_Y), method).transfer_matrix(backend.Coordinate(COORD.copy(), S0), 0.1)
    assert_close(tmat, drift_matrix(LENGTH))


def test_transfer_matrix_is_the_symplectic_jacobian_of_the_map(backend):
    steering = backend.Steering("S", LENGTH, KICK_X, KICK_Y, tilt=0.3)
    tmat = steering.transfer_matrix(coordinate(backend))
    numeric = numerical_jacobian(lambda v: steering.transfer(coordinate(backend, v))[0].vector, COORD)
    assert_close(tmat, numeric, atol=1.0e-8)
    assert_close(tmat.T @ SYMPLECTIC_J6 @ tmat, SYMPLECTIC_J6)


def test_zero_amplitude_response_is_the_thin_kick(backend):
    cood, _, _ = backend.Steering("S", LENGTH, KICK_X, KICK_Y).transfer(coordinate(backend, np.zeros(6)))
    assert_close(cood.vector, reference_map(LENGTH, np.zeros(6), LENGTH, KICK_X, KICK_Y))
    assert_close([cood.x, cood.px, cood.y, cood.py], [0.5 * LENGTH * KICK_X, KICK_X, 0.5 * LENGTH * KICK_Y, KICK_Y])


@pytest.mark.parametrize("tilt", [0.0, 0.3, np.pi / 2])
def test_tilted_kick(backend, tilt):
    cood, _, _ = backend.Steering("S", LENGTH, KICK_X, KICK_Y, tilt=tilt).transfer(coordinate(backend, np.zeros(6)))
    assert_close(cood.vector, reference_map(LENGTH, np.zeros(6), LENGTH, KICK_X, KICK_Y, tilt), err_msg=f"tilt={tilt}")


@pytest.mark.parametrize("delta", [1.0e-2, -2.0e-3])
def test_kick_is_a_canonical_momentum_kick_so_the_derived_angle_scales_with_momentum(backend, delta):
    vector = np.array([0.0, 0.0, 0.0, 0.0, 0.0, delta])
    cood, _, _ = backend.Steering("S", LENGTH, KICK_X, KICK_Y).transfer(coordinate(backend, vector))
    assert_close([cood.px, cood.py], [KICK_X, KICK_Y])
    assert_close([cood.xp, cood.yp], [KICK_X / (1.0 + delta), KICK_Y / (1.0 + delta)])


def test_coordinate_transfer_with_offset_is_analytic(backend):
    cood, _, _ = backend.Steering("S", LENGTH, KICK_X, KICK_Y, tilt=0.2).transfer(coordinate(backend))
    assert_close(cood.vector, reference_map(LENGTH, COORD, LENGTH, KICK_X, KICK_Y, 0.2))
    assert_close(cood.s, S0 + LENGTH)


def test_additive_dispersion_matches_finite_difference_in_delta(backend):
    steering = backend.Steering("S", LENGTH, KICK_X, KICK_Y)
    step = 1.0e-6
    shift = np.array([0.0, 0.0, 0.0, 0.0, 0.0, step])
    plus = steering.transfer(coordinate(backend, COORD + shift))[0].vector
    minus = steering.transfer(coordinate(backend, COORD - shift))[0].vector
    expected = (plus - minus) / (2.0 * step)
    expected[5] = 0.0
    assert_close(steering.dispersion(coordinate(backend)), expected, atol=1.0e-8)


def test_array_is_the_exact_map_along_the_magnet(backend):
    """The kick is uniformly distributed: x(s) = x0 + px0 s + kx s^2 / (2 L), px(s) = px0 + kx s / L."""
    arr, _, _ = backend.Steering("S", LENGTH, KICK_X, KICK_Y).transfer_array(coordinate(backend, s=0.0), ds=0.05, endpoint=True)
    s = np.asarray(arr.s, dtype=float)
    for k, s_val in enumerate(s):
        assert_close(np.asarray(arr.vector)[:, k], reference_map(LENGTH, COORD, s_val, KICK_X, KICK_Y), atol=1.0e-12,
                     err_msg=f"s={s_val}")


def test_envelope_transfer_uses_the_transverse_block_of_the_jacobian(backend):
    _, env, _ = backend.Steering("S", LENGTH, KICK_X, KICK_Y).transfer(
        coordinate(backend, np.zeros(6)), backend.Envelope(cov=COV.copy(), s=S0))
    tmat = drift_matrix(LENGTH)[:4, :4]
    assert_close(env.cov, tmat @ COV @ tmat.T, atol=1.0e-10)


def test_zero_length_applies_only_the_kick(backend):
    cood, _, _ = backend.Steering("S", 0.0, KICK_X, KICK_Y).transfer(coordinate(backend))
    assert_close(cood.vector, COORD + np.array([0.0, KICK_X, 0.0, KICK_Y, 0.0, 0.0]))


def test_backends_agree_on_outputs():
    py_cood, py_env, py_disp = pyegret.Steering("S", LENGTH, KICK_X, KICK_Y, tilt=0.2, ds=0.1).transfer(
        coordinate(pyegret), pyegret.Envelope(cov=COV.copy(), s=S0), pyegret.Dispersion())
    cpp_cood, cpp_env, cpp_disp = cppegret.Steering("S", LENGTH, KICK_X, KICK_Y, tilt=0.2, ds=0.1).transfer(
        coordinate(cppegret), cppegret.Envelope(cov=COV.copy(), s=S0), cppegret.Dispersion())
    assert_close(cpp_cood.vector, py_cood.vector, err_msg="coordinate parity")
    assert_close(cpp_env.cov, py_env.cov, atol=1.0e-10, err_msg="envelope parity")
    assert_close(cpp_disp.vector, py_disp.vector, err_msg="dispersion parity")
    py_arr, _, _ = pyegret.Steering("S", LENGTH, KICK_X, KICK_Y).transfer_array(coordinate(pyegret, s=0.0), ds=0.05)
    cpp_arr, _, _ = cppegret.Steering("S", LENGTH, KICK_X, KICK_Y).transfer_array(coordinate(cppegret, s=0.0), ds=0.05)
    assert_close(cpp_arr.vector, py_arr.vector, err_msg="array parity")
