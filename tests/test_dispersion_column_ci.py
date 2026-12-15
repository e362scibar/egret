# tests/test_dispersion_column_ci.py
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

"""CI checks that the dispersion is the delta column of the transfer matrix, in both backends."""

from __future__ import annotations

import numpy as np
import pytest

import egret.cpp as cppegret
import egret.python as pyegret

BACKENDS = [cppegret, pyegret]
DS = 0.05
ATOL = 1.0e-12
LENGTH = 0.4
BEND_ANGLE = 0.1
QUAD_K1 = 1.1
SEXTUPOLE_K2 = 12.0
LATTICE_DS_OFFSET = 0.15
LATTICE_DX_OFFSET = 2.0e-3
DELTA_INDEX = 5
DS_OFFSET = pytest.param({"ds": LATTICE_DS_OFFSET}, id="ds-offset")
START = np.array([1.0e-3, 2.0e-5, -5.0e-4, 1.0e-5, 0.0, 0.0])


def make_lattice(backend, **offsets):
    """Lattice with a bend, focusing, a sextupole, and a sub-lattice, so that the dispersion is non-trivial."""
    sub = backend.Lattice("sub", [backend.Sextupole("sx", LENGTH, SEXTUPOLE_K2), backend.Dipole("b2", LENGTH, BEND_ANGLE)])
    return backend.Lattice(
        "top",
        [
            backend.Quadrupole("q1", LENGTH, QUAD_K1),
            backend.Dipole("b1", LENGTH, BEND_ANGLE),
            sub,
            backend.Quadrupole("q2", LENGTH, -QUAD_K1),
        ],
        **offsets,
    )


def additive(tmat):
    """Delta column of a transfer matrix with the trivial delta entry set to zero."""
    column = np.array(tmat)[:, DELTA_INDEX].copy()
    column[DELTA_INDEX] = 0.0
    return column


@pytest.mark.parametrize("backend", BACKENDS)
def test_leaf_dispersion_is_the_matrix_column(backend):
    for elem in (backend.Dipole("b", LENGTH, BEND_ANGLE), backend.Quadrupole("q", LENGTH, QUAD_K1)):
        cood = backend.Coordinate(START.copy())
        assert np.max(np.abs(elem.dispersion(cood, DS) - additive(elem.transfer_matrix(cood, DS)))) < ATOL


@pytest.mark.parametrize("backend", BACKENDS)
def test_lattice_dispersion_is_the_matrix_column(backend):
    lattice = make_lattice(backend)
    cood = backend.Coordinate(START.copy())
    assert np.max(np.abs(lattice.dispersion(cood, DS) - additive(lattice.transfer_matrix(cood, DS)))) < ATOL


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("offsets", [DS_OFFSET, {"dx": LATTICE_DX_OFFSET}])
def test_lattice_with_offsets_dispersion_is_the_matrix_column(backend, offsets):
    lattice = make_lattice(backend, **offsets)
    cood = backend.Coordinate(START.copy())
    assert np.max(np.abs(lattice.dispersion(cood, DS) - additive(lattice.transfer_matrix(cood, DS)))) < ATOL


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("offsets", [{}, DS_OFFSET])
def test_dispersion_array_is_the_cumulative_matrix_column(backend, offsets):
    lattice = make_lattice(backend, **offsets)
    cood = backend.Coordinate(START.copy())
    disp, s_disp = lattice.dispersion_array(cood, DS, True)
    tmats, s_tmat = lattice.transfer_matrix_array(cood, DS, True)
    np.testing.assert_allclose(s_disp, s_tmat, atol=ATOL)
    disp = np.asarray(disp).reshape(len(s_disp), -1) if np.asarray(disp).shape[0] == len(s_disp) else np.asarray(disp).T
    expected = np.array([additive(tmat) for tmat in tmats])
    assert np.max(np.abs(disp - expected)) < ATOL


def test_cpp_and_python_dispersion_agree():
    cood = START.copy()
    results = [make_lattice(backend).dispersion(backend.Coordinate(cood.copy()), DS) for backend in BACKENDS]
    assert np.max(np.abs(results[0] - results[1])) < ATOL


FD_STEP = 1.0e-7
FD_ATOL = 1.0e-6


def finite_difference_jacobian(element, backend, vector):
    """Central-difference Jacobian of the one-element tracking map."""
    jac = np.zeros((len(vector), len(vector)))
    for k in range(len(vector)):
        step = np.zeros(len(vector))
        step[k] = FD_STEP
        plus = element.transfer(backend.Coordinate(vector + step), None, None, DS)[0].vector
        minus = element.transfer(backend.Coordinate(vector - step), None, None, DS)[0].vector
        jac[:, k] = (plus - minus) / (2.0 * FD_STEP)
    return jac


def make_linear_lattice(backend, **offsets):
    """Lattice of exactly integrable linear elements, so the finite-difference Jacobian is exact."""
    return backend.Lattice(
        "lin",
        [backend.Quadrupole("q1", LENGTH, QUAD_K1), backend.Dipole("b1", LENGTH, BEND_ANGLE), backend.Drift("d", LENGTH)],
        **offsets,
    )


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("offsets", [{}, DS_OFFSET, {"dx": LATTICE_DX_OFFSET}, {"dy": LATTICE_DX_OFFSET}])
def test_lattice_transfer_matrix_matches_the_tracking_jacobian(backend, offsets):
    lattice = make_linear_lattice(backend, **offsets)
    cood = backend.Coordinate(START.copy())
    tmat = np.array(lattice.transfer_matrix(cood, DS))
    assert np.max(np.abs(tmat - finite_difference_jacobian(lattice, backend, START))) < FD_ATOL


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("offsets", [DS_OFFSET, {"dx": LATTICE_DX_OFFSET}])
def test_leaf_transfer_matrix_matches_the_tracking_jacobian(backend, offsets):
    quad = backend.Quadrupole("q", LENGTH, QUAD_K1, **offsets)
    cood = backend.Coordinate(START.copy())
    tmat = np.array(quad.transfer_matrix(cood, DS))
    assert np.max(np.abs(tmat - finite_difference_jacobian(quad, backend, START))) < FD_ATOL


def make_leaf(backend, kind, **offsets):
    """Leaf element of the given kind: linear (quadrupole, dipole) or nonlinear (sextupole)."""
    if kind == "quadrupole":
        return backend.Quadrupole("q", LENGTH, QUAD_K1, **offsets)
    if kind == "dipole":
        return backend.Dipole("b", LENGTH, BEND_ANGLE, **offsets)
    return backend.Sextupole("sx", LENGTH, SEXTUPOLE_K2, **offsets)


LEAF_OFFSETS = [
    {"ds": LATTICE_DS_OFFSET},
    {"dx": LATTICE_DX_OFFSET},
    {"dx": LATTICE_DX_OFFSET, "dy": -LATTICE_DX_OFFSET, "ds": LATTICE_DS_OFFSET},
]


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("kind", ["quadrupole", "dipole", "sextupole"])
@pytest.mark.parametrize("offsets", LEAF_OFFSETS)
def test_leaf_with_offsets_matches_the_tracking_jacobian(backend, kind, offsets):
    element = make_leaf(backend, kind, **offsets)
    cood = backend.Coordinate(START.copy())
    tmat = np.array(element.transfer_matrix(cood, DS))
    assert np.max(np.abs(tmat - finite_difference_jacobian(element, backend, START))) < FD_ATOL


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("kind", ["quadrupole", "dipole", "sextupole"])
@pytest.mark.parametrize("offsets", LEAF_OFFSETS)
def test_leaf_matrix_array_endpoint_equals_the_matrix(backend, kind, offsets):
    element = make_leaf(backend, kind, **offsets)
    cood = backend.Coordinate(START.copy())
    tmat_array, s_array = element.transfer_matrix_array(cood, DS, True)
    assert abs(s_array[-1] - LENGTH) < ATOL
    assert np.max(np.abs(np.array(tmat_array)[-1] - np.array(element.transfer_matrix(cood, DS)))) < ATOL


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("kind", ["quadrupole", "sextupole"])
@pytest.mark.parametrize("offsets", LEAF_OFFSETS)
def test_leaf_matrix_array_interior_matches_the_tracking_jacobian(backend, kind, offsets):
    """Interior points of the array are Jacobians of the map from the entrance to that point, in the parent frame."""
    element = make_leaf(backend, kind, **offsets)
    cood = backend.Coordinate(START.copy())
    tmat_array, _ = element.transfer_matrix_array(cood, DS, True)
    # The array holds the map from the entrance, so compare one interior index with the finite difference of the tracked array
    index = 2
    jac = np.zeros((len(START), len(START)))
    for k in range(len(START)):
        step = np.zeros(len(START))
        step[k] = FD_STEP
        plus = element.transfer_array(backend.Coordinate(START + step), None, None, DS, True)[0].vector
        minus = element.transfer_array(backend.Coordinate(START - step), None, None, DS, True)[0].vector
        jac[:, k] = (np.array(plus)[:, index] - np.array(minus)[:, index]) / (2.0 * FD_STEP)
    assert np.max(np.abs(np.array(tmat_array)[index] - jac)) < FD_ATOL


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("offsets", LEAF_OFFSETS)
def test_leaf_dispersion_with_offsets_is_the_matrix_column(backend, offsets):
    element = make_leaf(backend, "dipole", **offsets)
    cood = backend.Coordinate(START.copy())
    assert np.max(np.abs(np.array(element.dispersion(cood, DS)) - additive(element.transfer_matrix(cood, DS)))) < ATOL
    tracked = element.transfer(cood, None, backend.Dispersion(np.zeros(len(START))), DS)[2].vector
    assert np.max(np.abs(np.array(tracked) - additive(element.transfer_matrix(cood, DS)))) < ATOL



@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("kind", ["quadrupole", "sextupole"])
@pytest.mark.parametrize("offsets", LEAF_OFFSETS)
def test_transfer_matrix_from_the_entrance_equals_the_matrix(backend, kind, offsets):
    element = make_leaf(backend, kind, **offsets)
    cood = backend.Coordinate(START.copy())
    from_s = np.array(element.transfer_matrix_from_s(0.0, cood, DS))
    assert np.max(np.abs(from_s - np.array(element.transfer_matrix(cood, DS)))) < ATOL
