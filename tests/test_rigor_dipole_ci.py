# tests/test_rigor_dipole_ci.py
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
"""CI checks of the canonical_rigor tracking of dipoles (exact bend body plus the quadrupole-component kick)."""

from __future__ import annotations

import numpy as np
import pytest

import egret.cpp as cppegret
import egret.python as pyegret

from _ci_helpers import assert_close, numerical_jacobian

BACKENDS = [cppegret, pyegret]
METHODS = ["midpoint", "rk4", "symplectic1", "symplectic2", "symplectic4"]
SYMPLECTIC_METHODS = ["symplectic1", "symplectic2", "symplectic4"]
ORDERS = {"midpoint": 2.0, "rk4": 4.0, "symplectic1": 1.0, "symplectic2": 2.0, "symplectic4": 4.0}
BEAM_ENERGY_EV = 1.0e9
ELECTRON_REST_ENERGY_EV = 510998.95
BETA0_SQ = 1.0 - (ELECTRON_REST_ENERGY_EV / BEAM_ENERGY_EV) ** 2
VECTOR = np.array([2.0e-3, 1.0e-2, -1.0e-3, -5.0e-3, 0.0, 3.0e-3])
LENGTH = 0.8
STEP = 0.05
REFERENCE_STEPS = 4096
EXACT_ATOL = 1.0e-12
JACOBIAN_ATOL = 1.0e-6
SYMPLECTIC_ATOL = 1.0e-12
ORDER_TOLERANCE = 0.5
LINEAR_ATOL = 1.0e-9
ANGLES = [0.1, 0.4, -0.2]
K1 = 1.2


def make(backend, angle: float, k1: float = 0.0):
    return backend.Dipole("B", LENGTH, angle, k1)


def configure(elem, method: str = "symplectic4", energy=BEAM_ENERGY_EV, tracking: str = "canonical_rigor"):
    if energy is not None:
        elem.set_beam_energy(energy)
    elem.set_tracking_method(tracking)
    elem.set_integration_method(method)
    return elem


def reference_rhs(vec, curvature, force, beta0_sq):
    """Independent right-hand side of the equations of motion of the exact Hamiltonian in a bend."""
    x, px, py, delta = vec[0], vec[1], vec[3], vec[5]
    p_long = np.sqrt(1.0 + 2.0 * delta + beta0_sq * delta**2 - px**2 - py**2)
    scale = (1.0 + curvature * x) / p_long
    return np.array(
        [
            scale * px,
            curvature * (p_long - 1.0) - curvature**2 * x + force[0],
            scale * py,
            force[1],
            1.0 - scale * (1.0 + beta0_sq * delta),
            0.0,
        ]
    )


def reference_bend(vec, angle, k1, n_step=REFERENCE_STEPS):
    """Fine classical RK4 integration of a combined-function dipole."""
    curvature = angle / LENGTH
    step = LENGTH / n_step
    vec = np.array(vec, dtype=float)

    def rhs(v):
        return reference_rhs(v, curvature, (-k1 * v[0], k1 * v[2]), BETA0_SQ)

    for _ in range(n_step):
        k_1 = rhs(vec)
        k_2 = rhs(vec + 0.5 * step * k_1)
        k_3 = rhs(vec + 0.5 * step * k_2)
        k_4 = rhs(vec + step * k_3)
        vec = vec + step * (k_1 + 2.0 * k_2 + 2.0 * k_3 + k_4) / 6.0
    return vec


def symplectic_form():
    form = np.zeros((6, 6))
    for i in range(3):
        form[2 * i, 2 * i + 1] = 1.0
        form[2 * i + 1, 2 * i] = -1.0
    return form


@pytest.mark.parametrize("angle", ANGLES)
@pytest.mark.parametrize("method", SYMPLECTIC_METHODS)
@pytest.mark.parametrize("backend", BACKENDS)
def test_pure_dipole_is_exact_for_any_step(backend, angle, method):
    """Without a gradient the symplectic steps consist of the exact body only, so even one step is exact."""
    out = configure(make(backend, angle), method).map_vector(VECTOR, LENGTH)
    assert_close(out, reference_bend(VECTOR, angle, 0.0), EXACT_ATOL)


@pytest.mark.parametrize("angle", ANGLES)
@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("backend", BACKENDS)
def test_convergence_order_with_gradient(backend, angle, method):
    exact = reference_bend(VECTOR, angle, K1, 8192)
    errors = []
    for divisor in (1.0, 2.0):
        elem = configure(make(backend, angle, K1), method)
        errors.append(np.abs(elem.map_vector(VECTOR, 0.2 / divisor) - exact).max())
    order = np.log2(errors[0] / errors[1])
    assert abs(order - ORDERS[method]) < ORDER_TOLERANCE, f"order={order}, errors={errors}"


@pytest.mark.parametrize("angle", ANGLES)
@pytest.mark.parametrize("method", SYMPLECTIC_METHODS)
@pytest.mark.parametrize("backend", BACKENDS)
def test_jacobian_is_derivative_and_symplectic(backend, angle, method):
    elem = configure(make(backend, angle, K1), method)
    tmat = np.asarray(elem.transfer_matrix(backend.Coordinate(VECTOR), STEP))
    jac = numerical_jacobian(lambda v: elem.map_vector(v, STEP), VECTOR)
    assert_close(tmat, jac, JACOBIAN_ATOL)
    form = symplectic_form()
    assert_close(tmat.T @ form @ tmat, form, SYMPLECTIC_ATOL)


@pytest.mark.parametrize("angle", ANGLES)
@pytest.mark.parametrize("backend", BACKENDS)
def test_pure_bend_jacobian_is_exact_derivative(backend, angle):
    elem = configure(make(backend, angle))
    tmat = np.asarray(elem.transfer_matrix(backend.Coordinate(VECTOR), LENGTH))
    jac = numerical_jacobian(lambda v: elem.map_vector(v, LENGTH), VECTOR, 1.0e-6)
    assert_close(tmat, jac, JACOBIAN_ATOL)


@pytest.mark.parametrize("k1", [0.0, K1])
@pytest.mark.parametrize("angle", ANGLES)
@pytest.mark.parametrize("backend", BACKENDS)
def test_linear_map_agrees_with_canonical2(backend, angle, k1):
    """The second-order expansion of the exact Hamiltonian is the canonical2 Hamiltonian (also with beta0 < 1)."""
    rigor = configure(make(backend, angle, k1), "symplectic4")
    canonical2 = configure(make(backend, angle, k1), tracking="canonical2")
    fine = 0.002
    assert_close(np.asarray(rigor.transfer_matrix(None, fine)), np.asarray(canonical2.transfer_matrix(None, fine)), LINEAR_ATOL)


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("angle", ANGLES)
def test_cpp_python_parity(angle, method):
    results = []
    for backend in BACKENDS:
        elem = configure(make(backend, angle, K1), method)
        results.append(
            (
                np.asarray(elem.map_vector(VECTOR, STEP)),
                np.asarray(elem.map_vector_array(VECTOR, STEP, True)),
                np.asarray(elem.transfer_matrix(backend.Coordinate(VECTOR), STEP)),
                np.asarray(elem.transfer_matrix_array(backend.Coordinate(VECTOR), STEP, True)[0]),
            )
        )
    for cpp_value, py_value in zip(*results):
        assert_close(cpp_value, py_value, EXACT_ATOL)


@pytest.mark.parametrize("backend", BACKENDS)
def test_array_end_matches_single_call(backend):
    elem = configure(make(backend, 0.2, K1))
    vecs = np.asarray(elem.map_vector_array(VECTOR, STEP, True))
    tmats, s_ary = elem.transfer_matrix_array(backend.Coordinate(VECTOR), STEP, True)
    assert vecs.shape[1] == len(s_ary) == len(tmats)
    assert_close(vecs[:, -1], elem.map_vector(VECTOR, STEP), EXACT_ATOL)
    assert_close(np.asarray(tmats)[-1], np.asarray(elem.transfer_matrix(backend.Coordinate(VECTOR), STEP)), EXACT_ATOL)


@pytest.mark.parametrize("backend", BACKENDS)
def test_dispersion_is_nonzero_and_close_to_sector_bend_value(backend):
    """For a pure sector bend the horizontal dispersion at the exit is rho (1 - cos(angle))."""
    angle = 0.2
    elem = configure(make(backend, angle), energy=None)
    tmat = np.asarray(elem.transfer_matrix(None, STEP))
    rho = LENGTH / angle
    assert tmat[0, 5] == pytest.approx(rho * (1.0 - np.cos(angle)), abs=LINEAR_ATOL)


@pytest.mark.parametrize("backend", BACKENDS)
def test_lattice_with_dipole_and_offsets_is_consistent(backend):
    bend = backend.Dipole("B", LENGTH, 0.2, K1, dx=1.0e-4, dy=-2.0e-4, ds=0.02)
    lat = backend.Lattice("lat", [backend.Drift("D", 0.4), bend, backend.Quadrupole("Q", 0.3, 1.0)])
    lat.set_tracking_method("canonical_rigor")
    lat.set_beam_energy(BEAM_ENERGY_EV)
    tmat = np.asarray(lat.transfer_matrix(backend.Coordinate(VECTOR), STEP))
    jac = numerical_jacobian(lambda v: np.asarray(lat.transfer(backend.Coordinate(v), None, None, STEP)[0].vector), VECTOR)
    assert_close(tmat, jac, JACOBIAN_ATOL)


CELL_DELTA = 1.0e-3
CHROMATIC_MIN = 1.0e-4


def cell(backend):
    """Small cell of quadrupoles and bends; its optics at delta != 0 shows the natural chromaticity."""
    bend_angle = np.pi / 8
    return backend.Lattice(
        "cell",
        [
            backend.Drift("d0", 0.4),
            backend.Quadrupole("QF", 0.3, 2.1),
            backend.Drift("d1", 0.3),
            backend.Dipole("B1", 1.0, bend_angle),
            backend.Drift("d2", 0.1),
            backend.Quadrupole("QD", 0.3, -1.8),
            backend.Drift("d3", 0.4),
        ],
    )


@pytest.mark.parametrize("backend", BACKENDS)
def test_natural_chromaticity_appears_only_in_canonical_rigor(backend):
    """The (x, px) block trace of the cell changes with delta in canonical_rigor but not in canonical2."""
    traces = {}
    for tracking in ("canonical2", "canonical_rigor"):
        lat = cell(backend)
        lat.set_tracking_method(tracking)
        lat.set_beam_energy(BEAM_ENERGY_EV)
        traces[tracking] = [
            np.trace(np.asarray(lat.transfer_matrix(backend.Coordinate(np.array([0.0, 0.0, 0.0, 0.0, 0.0, delta])), STEP))[:2, :2])
            for delta in (-CELL_DELTA, CELL_DELTA)
        ]
    assert abs(traces["canonical2"][1] - traces["canonical2"][0]) < EXACT_ATOL
    assert abs(traces["canonical_rigor"][1] - traces["canonical_rigor"][0]) > CHROMATIC_MIN


TINY_AMPLITUDE = 1.0e-6
TINY_ATOL = 1.0e-17
TINY_DIRECTION = np.array([1.0, 0.4, -0.7, 0.3, 0.0, 0.0])


@pytest.mark.parametrize("angle", ANGLES)
@pytest.mark.parametrize("backend", BACKENDS)
def test_pure_bend_keeps_precision_at_tiny_amplitude(backend, angle):
    """The odd part of the map at a tiny amplitude equals the linear map; no digits are lost to 1/h cancellation."""
    elem = configure(make(backend, angle), "symplectic4")
    step = 2.0 * LENGTH
    origin = backend.Coordinate(np.zeros(6))
    linear = np.asarray(elem.transfer_matrix(origin, ds=step))
    plus = elem.transfer(backend.Coordinate(TINY_AMPLITUDE * TINY_DIRECTION), ds=step)[0].vector
    minus = elem.transfer(backend.Coordinate(-TINY_AMPLITUDE * TINY_DIRECTION), ds=step)[0].vector
    odd = 0.5 * (np.asarray(plus) - np.asarray(minus))
    assert_close(odd, TINY_AMPLITUDE * (linear @ TINY_DIRECTION), atol=TINY_ATOL)


@pytest.mark.parametrize("step", [0.01, STEP, LENGTH])
@pytest.mark.parametrize("angle", ANGLES)
@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("backend", BACKENDS)
def test_pure_dipole_one_shot_is_independent_of_step_and_method(backend, method, angle, step):
    """Without a gradient the bend body is exact: ds and the integration method (even RK4) have no effect."""
    elem = configure(make(backend, angle), method)
    assert_close(elem.map_vector(VECTOR, step), reference_bend(VECTOR, angle, 0.0), EXACT_ATOL)
    cood = backend.Coordinate(VECTOR)
    ref = configure(make(backend, angle), "symplectic4")
    assert_close(
        np.asarray(elem.transfer_matrix(cood, step)), np.asarray(ref.transfer_matrix(cood, LENGTH)), EXACT_ATOL
    )


@pytest.mark.parametrize("angle", ANGLES)
@pytest.mark.parametrize("backend", BACKENDS)
def test_pure_dipole_array_endpoint_matches_one_shot(backend, angle):
    elem = configure(make(backend, angle))
    vecs = np.asarray(elem.map_vector_array(VECTOR, STEP, True))
    assert vecs.shape[1] > 2
    assert_close(vecs[:, -1], elem.map_vector(VECTOR, STEP), EXACT_ATOL)


@pytest.mark.parametrize("backend", BACKENDS)
def test_gradient_dipole_is_not_one_shot(backend):
    """A dipole with a gradient still depends on the step size (the one-shot path is not applied)."""
    coarse = configure(make(backend, 0.2, K1), "symplectic2").map_vector(VECTOR, LENGTH)
    fine = configure(make(backend, 0.2, K1), "symplectic2").map_vector(VECTOR, STEP / 5.0)
    assert np.abs(coarse - fine).max() > EXACT_ATOL
