# tests/test_geometric_v033_ci.py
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

"""Regression of the geometric tracking method against the v0.3.3 maps, in both backends.

The reference (tests/reference/v033_geometric_reference.json) was generated with egret v0.3.3 by
tests/reference/generate_v033_geometric_reference.py. The geometric state is (x, x', y, y') with x' = px / (1 + delta);
the canonical state of egret >= 0.4 is converted at the boundary, so the references are compared in x'. A dispersion
(eta_x, eta_px, ...) of the canonical state corresponds to eta_x' = (eta_px - x') / (1 + delta), and a geometric zero
dispersion is the canonical (0, x', 0, y', 0, 0).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

import egret.cpp as _cppegret
import egret.python as _pyegret
from _ci_helpers import GEOMETRIC, assert_close, numerical_jacobian, tracking_backend
from _geometric_cases import (
    ARRAY_STEP,
    CASE_BUILDERS,
    DELTAS,
    INPUT_GEOMETRIC,
    INTEGRATION_METHODS,
    STEP,
    build_case,
    integration_method_of,
)

cppegret = tracking_backend(_cppegret, GEOMETRIC)
pyegret = tracking_backend(_pyegret, GEOMETRIC)

REFERENCE = json.loads((Path(__file__).parent / "reference" / "v033_geometric_reference.json").read_text())
ATOL = 1.0e-12
FD_ATOL = 1.0e-8
IDX_PX, IDX_PY, IDX_Z, IDX_DELTA = 1, 3, 4, 5
# The v0.3.3 additive dispersions of the steering magnet (one factor 1 / (1 + delta) missing) and of the dipole (the term
# delta d(eta0)/d(delta) missing) were not the exact delta derivatives of their maps. Both were corrected, so they
# differ from v0.3.3 at delta != 0 and are checked through the finite-difference Jacobian instead.
EXACT_DISPERSION_PREFIXES = ("dipole", "steering", "sextupole", "octupole")
# The v0.3.3 transfer matrix of a nonlinear multipole was a linearized step matrix; the Jacobian is now the exact
# derivative of the integrated map (symplectic methods: analytic; midpoint, rk4: central differences of the step), so
# the matrices and the cumulative dispersions agree with v0.3.3 only up to the linearization
MULTIPOLE_LINEARIZATION_ATOL = 2.0e-2
MULTIPOLE_DISPERSION_ATOL = 1.0e-5
MULTIPOLE_FD_ATOL = 1.0e-7
MULTIPOLE_PARITY_ATOL = 1.0e-9


def is_multipole(name: str) -> bool:
    """True for the nonlinear multipole cases (named with their integration method)."""
    return integration_method_of(name) is not None


CASE_DELTA = [(name, delta) for name in CASE_BUILDERS for delta in DELTAS]


@pytest.fixture(params=[pyegret, cppegret], ids=["pyegret", "cppegret"])
def backend(request):
    return request.param


def canonical_input(delta: float) -> np.ndarray:
    """Canonical vector of the geometric reference input at the given delta."""
    vec = np.zeros(6)
    vec[:4] = INPUT_GEOMETRIC
    vec[[IDX_PX, IDX_PY]] *= 1.0 + delta
    vec[IDX_DELTA] = delta
    return vec


def to_slopes(vectors: np.ndarray, delta: float) -> np.ndarray:
    """Geometric (x, x', y, y') from canonical vectors of shape (6,) or (6, N)."""
    out = np.array(vectors[:4], dtype=float)
    out[[1, 3]] /= 1.0 + delta
    return out


def dispersion_to_slopes(disp: np.ndarray, vectors: np.ndarray, delta: float) -> np.ndarray:
    """Geometric dispersion (eta_x, eta_x', eta_y, eta_y') from canonical dispersions at the given canonical vectors."""
    out = np.array(disp[:4], dtype=float)
    out[[1, 3]] = (out[[1, 3]] - vectors[[1, 3]] / (1.0 + delta)) / (1.0 + delta)
    return out


def tmat_to_slopes(tmat: np.ndarray, delta: float) -> np.ndarray:
    """4x4 geometric transfer matrix from canonical 6x6 matrices of shape (6, 6) or (N, 6, 6)."""
    scale = np.diag([1.0, 1.0 + delta, 1.0, 1.0 + delta])
    return np.linalg.inv(scale) @ np.asarray(tmat)[..., :4, :4] @ scale


def initial_dispersion(delta: float) -> np.ndarray:
    """Canonical dispersion that corresponds to a geometric zero dispersion at the reference input."""
    disp = np.zeros(6)
    disp[[1, 3]] = INPUT_GEOMETRIC[[1, 3]]
    return disp


@pytest.mark.parametrize(("name", "delta"), CASE_DELTA)
def test_transfer_matches_v033(backend, name, delta):
    ref = REFERENCE[f"{name}|{delta}"]
    elem = build_case(name, backend)
    vec0 = canonical_input(delta)
    disp0 = backend.Dispersion(initial_dispersion(delta))
    cood, _, disp = elem.transfer(backend.Coordinate(vec0.copy()), None, disp0, STEP)
    assert_close(to_slopes(cood.vector, delta), ref["vec"], ATOL, f"{name} vector")
    if not (name.startswith(EXACT_DISPERSION_PREFIXES) and delta != 0.0):
        atol = MULTIPOLE_DISPERSION_ATOL if is_multipole(name) else ATOL
        assert_close(dispersion_to_slopes(disp.vector, cood.vector, delta), ref["disp"], atol, f"{name} dispersion")
    tmat_atol = MULTIPOLE_LINEARIZATION_ATOL if is_multipole(name) else ATOL
    assert_close(
        tmat_to_slopes(elem.transfer_matrix(backend.Coordinate(vec0.copy()), STEP), delta), ref["tmat"], tmat_atol
    )
    assert cood.vector[IDX_DELTA] == delta
    assert cood.vector[IDX_Z] == 0.0


@pytest.mark.parametrize(("name", "delta"), CASE_DELTA)
def test_arrays_match_v033(backend, name, delta):
    ref = REFERENCE[f"{name}|{delta}"]
    elem = build_case(name, backend)
    vec0 = canonical_input(delta)
    disp0 = backend.Dispersion(initial_dispersion(delta))
    cood_arr, _, disp_arr = elem.transfer_array(backend.Coordinate(vec0.copy()), None, disp0, ARRAY_STEP, True)
    tmat_arr, s_arr = elem.transfer_matrix_array(backend.Coordinate(vec0.copy()), ARRAY_STEP, True)
    assert_close(s_arr, ref["arr_s"], ATOL)
    assert_close(to_slopes(cood_arr.vector, delta), ref["arr_vec"], ATOL, f"{name} vector array")
    if not (name.startswith(EXACT_DISPERSION_PREFIXES) and delta != 0.0):
        assert_close(
            dispersion_to_slopes(disp_arr.vector, cood_arr.vector, delta),
            ref["arr_disp"],
            MULTIPOLE_DISPERSION_ATOL if is_multipole(name) else ATOL,
            f"{name} dispersion array",
        )
    tmat_atol = MULTIPOLE_LINEARIZATION_ATOL if is_multipole(name) else ATOL
    assert_close(tmat_to_slopes(tmat_arr, delta), ref["arr_tmat"], tmat_atol, f"{name} matrix array")


@pytest.mark.parametrize(("name", "delta"), CASE_DELTA)
def test_jacobian_is_derivative_of_the_map(backend, name, delta):
    elem = build_case(name, backend)
    vec0 = canonical_input(delta)

    def tracked(vec):
        return np.asarray(elem.transfer(backend.Coordinate(vec), None, None, STEP)[0].vector)

    expected = numerical_jacobian(tracked, vec0)
    tmat = np.asarray(elem.transfer_matrix(backend.Coordinate(vec0.copy()), STEP))
    atol = MULTIPOLE_FD_ATOL if is_multipole(name) else FD_ATOL
    assert_close(tmat, expected, atol, f"{name} jacobian")


@pytest.mark.parametrize("name", CASE_BUILDERS)
def test_matches_canonical2_at_zero_delta(name):
    """At delta = 0 the geometric and the canonical2 maps agree."""
    for backend in (_pyegret, _cppegret):
        geometric = build_case(name, tracking_backend(backend, GEOMETRIC))
        canonical2 = build_case(name, tracking_backend(backend, "canonical2"))
        vec0 = canonical_input(0.0)
        out_g = geometric.transfer(backend.Coordinate(vec0.copy()), None, None, STEP)[0].vector
        out_c = canonical2.transfer(backend.Coordinate(vec0.copy()), None, None, STEP)[0].vector
        # z is excluded: canonical2 adds the path-length change of the bend, geometric leaves z untouched
        keep = [i for i in range(6) if i != IDX_Z]
        assert_close(np.asarray(out_g)[keep], np.asarray(out_c)[keep], ATOL, f"{name} map")
        tmat_g = np.asarray(geometric.transfer_matrix(backend.Coordinate(vec0.copy()), STEP))
        tmat_c = np.asarray(canonical2.transfer_matrix(backend.Coordinate(vec0.copy()), STEP))
        assert_close(
            tmat_g[:4, :4],
            tmat_c[:4, :4],
            MULTIPOLE_LINEARIZATION_ATOL if is_multipole(name) else ATOL,
            f"{name} matrix",
        )
        # the beta0 phase slip is not part of the geometric maps
        assert_close(tmat_g[IDX_Z, :], np.eye(6)[IDX_Z], ATOL)


@pytest.mark.parametrize("name", CASE_BUILDERS)
def test_cpp_py_parity(name):
    vec0 = canonical_input(DELTAS[1])
    results = []
    for backend in (pyegret, cppegret):
        elem = build_case(name, backend)
        cood = elem.transfer(backend.Coordinate(vec0.copy()), None, None, STEP)[0].vector
        results.append((np.asarray(cood), np.asarray(elem.transfer_matrix(backend.Coordinate(vec0.copy()), STEP))))
    assert_close(results[0][0], results[1][0], ATOL)
    # Central differences of the step map differ between the backends at the round-off level divided by the step
    assert_close(results[0][1], results[1][1], MULTIPOLE_PARITY_ATOL if is_multipole(name) else ATOL)
