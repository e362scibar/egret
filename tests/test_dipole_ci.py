# tests/test_dipole_ci.py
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

"""CI checks for the Dipole element (pytest counterpart of test_dipole_parity.ipynb).

The dipole is the exact flow of the strict second-order Hamiltonian, with h = 1 / rho,
    H = (px^2 + py^2) / 2 + (k1 + h^2) x^2 / 2 - k1 y^2 / 2 - h delta x,
so the optics has no chromaticity (it equals the v0.3.3 map at delta = 0) and dz/ds = dH/d(delta) = -h x.
The edge angles, the pole-face curvatures and the tilt do not enter the map.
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
                         linear_magnet_reference, numerical_jacobian)

LENGTH = 1.0
ANGLE = 0.1
COORD = np.array([1.0e-3, 2.0e-4, -5.0e-4, 1.0e-4, -0.02, 3.0e-4])  # x, px, y, py, z, delta
S0 = 0.25
DS = 0.1
DELTAS = (0.0, 1.0e-3, -2.0e-3, 0.02)
ZERO_VECTOR = np.zeros(6)
JACOBIAN_ATOL = 1.0e-7
ODE_COMPARE_ATOL = 1.0e-12
COV = np.zeros((4, 4))
COV[0:2, 0:2] = np.array([[5.0, -0.3], [-0.3, 1.09 / 5.0]])
COV[2:4, 2:4] = np.array([[3.0, 0.1], [0.1, 1.01 / 3.0]])


@pytest.fixture(params=[pyegret, cppegret], ids=["pyegret", "cppegret"])
def backend(request):
    return request.param


def with_delta(delta: float, vector: np.ndarray = COORD) -> np.ndarray:
    out = vector.copy()
    out[5] = delta
    return out


def reference_map(positions, length: float, angle: float, k1: float, vector: np.ndarray) -> np.ndarray:
    """Direct integration of the dipole Hamiltonian."""
    h = angle / length
    return linear_magnet_reference(vector, positions, np.diag([k1 + h * h, -k1]),
                                   lambda d: np.array([h * d, 0.0]), np.array([h, 0.0]))


def sector_matrix(length: float, angle: float) -> np.ndarray:
    """v0.3.3 sector bend at delta = 0 in (x, x', y, y') = (x, px, y, py): x-plane sector map, y-plane drift."""
    rho = length / angle
    phi = angle
    tmat = np.eye(4)
    tmat[0:2, 0:2] = np.array([[np.cos(phi), rho * np.sin(phi)], [-np.sin(phi) / rho, np.cos(phi)]])
    tmat[2, 3] = length
    return tmat


def sector_dispersion(length: float, angle: float) -> np.ndarray:
    rho = length / angle
    return np.array([rho * (1.0 - np.cos(angle)), np.sin(angle), 0.0, 0.0])


def test_constructor_attributes_rho_and_copy(backend):
    dip = backend.Dipole("B", LENGTH, ANGLE, k1=0.3, dx=1.0e-3, info="bend")
    assert_close(dip.length, LENGTH)
    assert_close(dip.angle, ANGLE)
    assert_close(dip.k1, 0.3)
    assert_close(dip.rho, LENGTH / ANGLE)
    copied = dip.copy()
    assert_close(copied.rho, LENGTH / ANGLE)
    copied.k1 = 1.0
    assert_close(dip.k1, 0.3, err_msg="original k1 changed by copy")


def test_zero_angle_is_rejected(backend):
    with pytest.raises(ValueError):
        backend.Dipole("B", LENGTH, 0.0)


def test_length_setter_updates_rho_and_transfer(backend):
    dip = backend.Dipole("B", LENGTH, ANGLE)
    dip.length = 2.0
    assert_close(dip.rho, 2.0 / ANGLE)
    assert_close(dip.transfer_matrix()[:4, :4], sector_matrix(2.0, ANGLE), err_msg="transfer after length setter")


def test_angle_setter_updates_rho_and_transfer_and_rejects_zero(backend):
    dip = backend.Dipole("B", LENGTH, ANGLE)
    dip.angle = 0.05
    assert_close(dip.rho, LENGTH / 0.05)
    assert_close(dip.transfer_matrix()[:4, :4], sector_matrix(LENGTH, 0.05), err_msg="transfer after angle setter")
    with pytest.raises(ValueError):
        dip.angle = 0.0


@pytest.mark.parametrize("delta", DELTAS)
def test_sector_transfer_matrix_is_the_v030_map_at_the_reference_momentum_for_any_delta(backend, delta):
    """v0.3.3 had a chromatic sector map; the strict second-order optics does not depend on delta."""
    tmat = backend.Dipole("B", LENGTH, ANGLE).transfer_matrix(backend.Coordinate(with_delta(delta), S0), DS)
    assert_close(tmat[:4, :4], sector_matrix(LENGTH, ANGLE), err_msg=f"delta={delta}")


@pytest.mark.parametrize("method", METHODS)
def test_method_does_not_change_the_matrix(backend, method):
    tmat = with_method(backend.Dipole("B", LENGTH, ANGLE), method).transfer_matrix(backend.Coordinate(ZERO_VECTOR.copy(), S0), DS)
    assert_close(tmat[:4, :4], sector_matrix(LENGTH, ANGLE), err_msg=method)


@pytest.mark.parametrize("k1", [0.0, 0.3, -0.3])
@pytest.mark.parametrize("delta", DELTAS)
def test_map_matches_direct_integration(backend, k1, delta):
    vector = with_delta(delta)
    out = backend.Dipole("B", LENGTH, ANGLE, k1=k1).map_vector(vector.copy(), DS)
    assert_close(out, reference_map(LENGTH, LENGTH, ANGLE, k1, vector)[:, 0], atol=ODE_COMPARE_ATOL, err_msg=f"k1={k1} delta={delta}")


def test_small_quadrupole_component_recovers_sector_bend(backend):
    tmat = backend.Dipole("B", LENGTH, ANGLE, k1=1.0e-9).transfer_matrix()
    assert_close(tmat[:4, :4], sector_matrix(LENGTH, ANGLE), atol=1.0e-7)


@pytest.mark.parametrize("k1", [0.0, 0.3, -0.3])
def test_transfer_matrix_is_the_symplectic_jacobian_of_the_map(backend, k1):
    dip = backend.Dipole("B", LENGTH, ANGLE, k1=k1)
    tmat = dip.transfer_matrix(backend.Coordinate(COORD.copy(), S0), DS)
    assert_close(tmat, numerical_jacobian(lambda vec: dip.map_vector(vec, DS), COORD), atol=JACOBIAN_ATOL)
    assert_close(tmat.T @ SYMPLECTIC_J6 @ tmat, SYMPLECTIC_J6, atol=1.0e-12)


def test_dipole_changes_z_only_through_the_bending_field(backend):
    """z' = -h x: a particle on the design orbit at delta = 0 keeps z; a displaced one gains -h integral(x)."""
    dip = backend.Dipole("B", LENGTH, ANGLE)
    assert_close(dip.map_vector(ZERO_VECTOR.copy(), DS)[4], 0.0)
    out = dip.map_vector(np.array([1.0e-3, 0.0, 0.0, 0.0, 0.0, 0.0]), DS)
    h = ANGLE / LENGTH
    assert_close(out[4], -h * 1.0e-3 * np.sin(h * LENGTH) / h)


def test_dispersion_is_analytic_and_the_path_length_is_the_arc_excess(backend):
    disp = backend.Dipole("B", LENGTH, ANGLE).dispersion(backend.Coordinate(ZERO_VECTOR.copy(), 0.0), DS)
    assert_close(disp[:4], sector_dispersion(LENGTH, ANGLE))
    assert_close(disp[5], 0.0)
    # R56 of a sector bend: -(L - rho sin(angle)) with the z' = -h x convention
    rho = LENGTH / ANGLE
    assert_close(disp[4], -(LENGTH - rho * np.sin(ANGLE)))


@pytest.mark.parametrize("delta", DELTAS)
def test_dispersion_is_momentum_derivative_of_the_map(backend, delta):
    dip = backend.Dipole("B", LENGTH, ANGLE, k1=0.3)
    step = 1.0e-6
    expected = (dip.map_vector(with_delta(delta + step), DS) - dip.map_vector(with_delta(delta - step), DS)) / (2.0 * step)
    actual = dip.dispersion(backend.Coordinate(with_delta(delta), S0), DS)
    assert_close(actual[:5], expected[:5], atol=1.0e-8, err_msg=f"delta={delta}")


def test_coordinate_transfer_is_analytic_and_offsets_are_consistent(backend):
    vector = with_delta(0.0)
    cood, _, _ = backend.Dipole("B", LENGTH, ANGLE).transfer(backend.Coordinate(vector.copy(), S0))
    assert_close(cood.vector[:4], sector_matrix(LENGTH, ANGLE) @ vector[:4])
    assert_close(cood.s, S0 + LENGTH)
    py, _, _ = pyegret.Dipole("B", LENGTH, ANGLE, dx=1.0e-3, dy=-2.0e-3, ds=2.0e-3).transfer(pyegret.Coordinate(COORD.copy(), S0))
    cpp, _, _ = cppegret.Dipole("B", LENGTH, ANGLE, dx=1.0e-3, dy=-2.0e-3, ds=2.0e-3).transfer(cppegret.Coordinate(COORD.copy(), S0))
    assert_close(cpp.vector, py.vector, err_msg="offset coordinate parity")


def test_envelope_transfer_is_analytic(backend):
    _, env, _ = backend.Dipole("B", LENGTH, ANGLE).transfer(
        backend.Coordinate(ZERO_VECTOR.copy(), S0), backend.Envelope(cov=COV.copy(), s=S0))
    tmat = sector_matrix(LENGTH, ANGLE)
    assert_close(env.cov, tmat @ COV @ tmat.T, atol=1.0e-10)


@pytest.mark.parametrize("endpoint", [True, False])
def test_transfer_matrix_array_parity_and_layout(endpoint):
    py_arr, py_s = pyegret.Dipole("B", LENGTH, ANGLE, k1=0.2).transfer_matrix_array(pyegret.Coordinate(COORD.copy(), S0), ds=0.25, endpoint=endpoint)
    cpp_arr, cpp_s = cppegret.Dipole("B", LENGTH, ANGLE, k1=0.2).transfer_matrix_array(cppegret.Coordinate(COORD.copy(), S0), ds=0.25, endpoint=endpoint)
    assert np.asarray(cpp_arr).shape == (len(cpp_s), 6, 6)
    assert_close(cpp_s, py_s)
    assert_close(cpp_arr, py_arr)


def test_map_array_follows_the_map(backend):
    dip = backend.Dipole("B", LENGTH, ANGLE, k1=0.2)
    vectors = np.asarray(dip.map_vector_array(COORD.copy(), 0.25, True))
    s = dip.s_array(0.25, True)
    assert_close(vectors, reference_map(s, LENGTH, ANGLE, 0.2, COORD), atol=ODE_COMPARE_ATOL)


def test_offset_transfer_from_inside_matches_between_backends():
    """Transfer from a point inside a dipole with element offsets, through the envelope and dispersion."""
    def run(module):
        element = module.Dipole("D", 1.2, 0.25, dx=1.5e-3, dy=-8.0e-4, ds=2.0e-3)
        cood0 = module.Coordinate(np.array([1.0e-3, -2.0e-4, 3.0e-4, 4.0e-4, -0.1, 0.01]), 0.2)
        disp0 = module.Dispersion(np.array([2.0e-4, -1.0e-4, 5.0e-5, 1.0e-4, 0.0, 0.0]), 0.2)
        return element.transfer_from_s(0.35, cood0, module.Envelope(), disp0, ds=0.05)
    py_cood, py_env, py_disp = run(pyegret)
    cpp_cood, cpp_env, cpp_disp = run(cppegret)
    assert_close(cpp_cood.vector, py_cood.vector)
    assert_close(cpp_env.cov, py_env.cov)
    assert_close(cpp_disp.vector, py_disp.vector)


@pytest.mark.parametrize("dx, dy, ds", ALIGNMENT_CASES)
def test_alignment_matches_the_centred_map(backend, dx, dy, ds):
    centred = backend.Dipole("B", LENGTH, ANGLE)
    cood, _, _ = backend.Dipole("B", LENGTH, ANGLE, dx=dx, dy=dy, ds=ds).transfer(backend.Coordinate(COORD.copy(), S0), None, None, DS)
    expected = aligned_reference(lambda vec: centred.map_vector(vec, DS), COORD, dx, dy, ds)
    assert_close(cood.vector, expected, err_msg=f"dx={dx} dy={dy} ds={ds}")


@pytest.mark.parametrize("dx, dy, ds", ALIGNMENT_CASES)
def test_alignment_envelope_follows_conjugated_map(backend, dx, dy, ds):
    """The envelope is transported by the transverse matrix with the longitudinal offset."""
    _, env, _ = backend.Dipole("B", LENGTH, ANGLE, dx=dx, dy=dy, ds=ds).transfer(
        backend.Coordinate(ZERO_VECTOR.copy(), S0), backend.Envelope(cov=COV.copy(), s=S0), None, DS)
    centred = backend.Dipole("B", LENGTH, ANGLE).transfer_matrix(backend.Coordinate(ZERO_VECTOR.copy(), 0.0), DS)
    tmat = aligned_matrix(centred, ds)[:4, :4]
    assert_close(env.cov, tmat @ COV @ tmat.T, atol=1.0e-10, err_msg=f"ds={ds}")
