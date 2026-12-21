# tests/test_rigor_straight_ci.py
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
"""CI checks of the canonical_rigor tracking of straight elements (drift, steering, quadrupole, sextupole, octupole)."""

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
VECTOR = np.array([2.0e-3, 1.0e-3, -1.0e-3, -5.0e-4, 0.0, 3.0e-3])
STEP = 0.05
REFERENCE_STEPS = 2048
EXACT_ATOL = 1.0e-12
JACOBIAN_ATOL = 1.0e-6
SYMPLECTIC_ATOL = 1.0e-12
ORDER_TOLERANCE = 0.5
SMALL_AMPLITUDE = 1.0e-3
FINE_STEP = 0.005
CUBIC_RATIO_RANGE = (6.0, 10.0)
KINDS = ["drift", "steering", "quadrupole", "tilted_quadrupole", "sextupole", "octupole", "thick_steering"]


def make(backend, kind: str):
    factories = {
        "drift": lambda: backend.Drift("D", 1.0),
        "steering": lambda: backend.Steering("T", 0.0, 1.0e-3, -2.0e-3),
        "thick_steering": lambda: backend.Steering("T", 0.4, 1.0e-3, -2.0e-3, tilt=0.2),
        "quadrupole": lambda: backend.Quadrupole("Q", 0.5, 1.5),
        "tilted_quadrupole": lambda: backend.Quadrupole("Q", 0.5, 1.5, tilt=0.3, kick_x=1.0e-4, kick_y=-2.0e-4),
        "sextupole": lambda: backend.Sextupole("S", 0.3, 40.0),
        "octupole": lambda: backend.Octupole("O", 0.3, 2000.0),
    }
    return factories[kind]()


def configure(elem, method: str = "symplectic4", energy=BEAM_ENERGY_EV, tracking: str = "canonical_rigor"):
    if energy is not None:
        elem.set_beam_energy(energy)
    elem.set_tracking_method(tracking)
    elem.set_integration_method(method)
    return elem


def reference_rhs(vec, force, beta0_sq):
    """Independent right-hand side of the straight-element equations of motion."""
    px, py, delta = vec[1], vec[3], vec[5]
    p_long = np.sqrt(1.0 + 2.0 * delta + beta0_sq * delta**2 - px**2 - py**2)
    return np.array(
        [px / p_long, force[0], py / p_long, force[1], 1.0 - (1.0 + beta0_sq * delta) / p_long, 0.0]
    )


def reference_drift(vec, length, beta0_sq, n_step=REFERENCE_STEPS):
    """Fine classical RK4 integration of the drift equations of motion."""
    step = length / n_step
    vec = np.array(vec, dtype=float)
    for _ in range(n_step):
        k1 = reference_rhs(vec, (0.0, 0.0), beta0_sq)
        k2 = reference_rhs(vec + 0.5 * step * k1, (0.0, 0.0), beta0_sq)
        k3 = reference_rhs(vec + 0.5 * step * k2, (0.0, 0.0), beta0_sq)
        k4 = reference_rhs(vec + step * k3, (0.0, 0.0), beta0_sq)
        vec = vec + step * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0
    return vec


def symplectic_form():
    form = np.zeros((6, 6))
    for i in range(3):
        form[2 * i, 2 * i + 1] = 1.0
        form[2 * i + 1, 2 * i] = -1.0
    return form


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("backend", BACKENDS)
def test_drift_matches_fine_rk4_reference(backend, method):
    out = configure(backend.Drift("D", 1.0), method).map_vector(VECTOR, STEP)
    assert_close(out, reference_drift(VECTOR, 1.0, BETA0_SQ), EXACT_ATOL)


@pytest.mark.parametrize("backend", BACKENDS)
def test_unset_energy_uses_beta0_one(backend):
    out = configure(backend.Drift("D", 1.0), energy=None).map_vector(VECTOR, STEP)
    assert_close(out, reference_drift(VECTOR, 1.0, 1.0), EXACT_ATOL)


@pytest.mark.parametrize("kind", ["quadrupole", "tilted_quadrupole", "sextupole", "octupole"])
@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("backend", BACKENDS)
def test_convergence_order(backend, kind, method):
    exact = configure(make(backend, kind), "rk4").map_vector(VECTOR, make(backend, kind).length / REFERENCE_STEPS)
    errors = []
    for divisor in (1.0, 2.0):
        elem = configure(make(backend, kind), method)
        errors.append(np.abs(elem.map_vector(VECTOR, 0.1 / divisor) - exact).max())
    order = np.log2(errors[0] / errors[1])
    assert abs(order - ORDERS[method]) < ORDER_TOLERANCE, f"order={order}, errors={errors}"


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("method", SYMPLECTIC_METHODS)
@pytest.mark.parametrize("backend", BACKENDS)
def test_jacobian_is_derivative_and_symplectic(backend, kind, method):
    elem = configure(make(backend, kind), method)
    tmat = np.asarray(elem.transfer_matrix(backend.Coordinate(VECTOR), STEP))
    if elem.length > 0.0:
        jac = numerical_jacobian(lambda v: elem.map_vector(v, STEP), VECTOR)
        assert_close(tmat, jac, JACOBIAN_ATOL)
    form = symplectic_form()
    assert_close(tmat.T @ form @ tmat, form, SYMPLECTIC_ATOL)


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("backend", BACKENDS)
def test_array_end_matches_single_call(backend, kind):
    elem = configure(make(backend, kind))
    vecs = np.asarray(elem.map_vector_array(VECTOR, STEP, True))
    tmats, s_ary = elem.transfer_matrix_array(backend.Coordinate(VECTOR), STEP, True)
    assert vecs.shape[1] == len(s_ary) == len(tmats)
    assert_close(vecs[:, -1], elem.map_vector(VECTOR, STEP), EXACT_ATOL)
    assert_close(np.asarray(tmats)[-1], np.asarray(elem.transfer_matrix(backend.Coordinate(VECTOR), STEP)), EXACT_ATOL)


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("kind", KINDS)
def test_cpp_python_parity(kind, method):
    results = []
    for backend in BACKENDS:
        elem = configure(make(backend, kind), method)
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


@pytest.mark.parametrize("kind", ["quadrupole", "sextupole", "octupole"])
@pytest.mark.parametrize("backend", BACKENDS)
def test_small_amplitude_agrees_with_canonical2_to_third_order(backend, kind):
    """Without beam energy and at delta = 0 the transverse maps differ only at the cubic order of the amplitude."""
    diffs = []
    for amplitude in (SMALL_AMPLITUDE, 2.0 * SMALL_AMPLITUDE):
        vec = amplitude * np.array([1.0, 0.5, -0.7, 0.3, 0.0, 0.0])
        rigor = configure(make(backend, kind), energy=None).map_vector(vec, FINE_STEP)
        canonical2 = configure(make(backend, kind), energy=None, tracking="canonical2").map_vector(vec, FINE_STEP)
        diffs.append(np.abs((rigor - canonical2)[:4]).max())
    assert diffs[0] > 0.0
    assert CUBIC_RATIO_RANGE[0] < diffs[1] / diffs[0] < CUBIC_RATIO_RANGE[1]


@pytest.mark.parametrize("backend", BACKENDS)
def test_natural_chromaticity_of_a_quadrupole(backend):
    """The exact Hamiltonian focuses an off-momentum particle less (x' = px / (1 + delta)); canonical2 does not."""
    delta = 1.0e-2
    vec = np.array([1.0e-3, 0.0, 0.0, 0.0, 0.0, delta])
    rigor = configure(backend.Quadrupole("Q", 0.5, 1.5), energy=None).map_vector(vec, STEP)
    canonical2 = configure(backend.Quadrupole("Q", 0.5, 1.5), energy=None, tracking="canonical2").map_vector(
        vec, STEP
    )
    assert abs(rigor[0] - canonical2[0]) > 1.0e-7


@pytest.mark.parametrize("backend", BACKENDS)
def test_zero_length_steering_applies_thin_kick(backend):
    elem = configure(backend.Steering("T", 0.0, 1.0e-3, -2.0e-3))
    out = elem.map_vector(VECTOR, STEP)
    expected = VECTOR.copy()
    expected[1] += 1.0e-3
    expected[3] += -2.0e-3
    assert_close(out, expected, EXACT_ATOL)
    arr = np.asarray(elem.map_vector_array(VECTOR, STEP, True))
    assert arr.shape == (6, 1)
    assert_close(arr[:, 0], expected, EXACT_ATOL)


@pytest.mark.parametrize("backend", BACKENDS)
def test_thick_steering_gives_total_kick_and_exact_drift(backend):
    elem = configure(backend.Steering("T", 0.4, 1.0e-3, 0.0), energy=None)
    vec = np.zeros(6)
    out = elem.map_vector(vec, 0.01)
    assert out[1] == pytest.approx(1.0e-3, abs=EXACT_ATOL)
    assert out[0] == pytest.approx(0.5 * 1.0e-3 * 0.4, rel=1.0e-3)


@pytest.mark.parametrize("backend", BACKENDS)
def test_lattice_of_straight_elements_with_offsets(backend):
    """A lattice with offsets tracks consistently with its transfer matrix under canonical_rigor."""
    quad = backend.Quadrupole("Q", 0.5, 1.5, dx=1.0e-4, dy=-2.0e-4, ds=0.02)
    lat = backend.Lattice("lat", [backend.Drift("D", 0.4), quad, backend.Drift("D2", 0.4)])
    lat.set_tracking_method("canonical_rigor")
    lat.set_beam_energy(BEAM_ENERGY_EV)
    tmat = np.asarray(lat.transfer_matrix(backend.Coordinate(VECTOR), STEP))
    jac = numerical_jacobian(lambda v: np.asarray(lat.transfer(backend.Coordinate(v), None, None, STEP)[0].vector), VECTOR)
    assert_close(tmat, jac, JACOBIAN_ATOL)


@pytest.mark.parametrize("step", [0.01, STEP, 0.7, 5.0])
@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("backend", BACKENDS)
def test_drift_one_shot_is_independent_of_step_and_method(backend, method, step):
    """The drift is the exact body, so map_vector and transfer_matrix ignore ds and the integration method."""
    elem = configure(backend.Drift("D", 1.0), method)
    ref = configure(backend.Drift("D", 1.0), "symplectic4")
    assert_close(elem.map_vector(VECTOR, step), ref.map_vector(VECTOR, 1.0), EXACT_ATOL)
    cood = backend.Coordinate(VECTOR)
    assert_close(
        np.asarray(elem.transfer_matrix(cood, step)), np.asarray(ref.transfer_matrix(cood, 1.0)), EXACT_ATOL
    )


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("backend", BACKENDS)
def test_drift_one_shot_jacobian_is_exact_derivative_and_symplectic(backend, method):
    elem = configure(backend.Drift("D", 1.0), method)
    mat = np.asarray(elem.transfer_matrix(backend.Coordinate(VECTOR), STEP))
    assert_close(mat, numerical_jacobian(lambda v: elem.map_vector(v, STEP), VECTOR), JACOBIAN_ATOL)
    form = symplectic_form()
    assert_close(mat.T @ form @ mat, form, SYMPLECTIC_ATOL)


@pytest.mark.parametrize("backend", BACKENDS)
def test_drift_array_still_follows_step(backend):
    """Trajectories inside the element keep the step size; the endpoint agrees with the one-shot map."""
    elem = configure(backend.Drift("D", 1.0))
    vecs = np.asarray(elem.map_vector_array(VECTOR, STEP, True))
    assert vecs.shape[1] == round(1.0 / STEP) + 1
    assert_close(vecs[:, -1], elem.map_vector(VECTOR, STEP), EXACT_ATOL)


STEERING_LENGTH = 0.4
STEERING_KICK = (1.0e-3, -2.0e-3)
STEERING_TILT = 0.2
STEERING_ATOL = 1.0e-12
# Kicks below / above the switch to the closed form (|F| L = 1e-8)
SMALL_KICKS = [0.0, 1.0e-12, 5.0e-9, 2.0e-8, 1.0e-6]
# Strong kicks (beyond the paraxial regime) still agree with the reference
LARGE_KICKS = [0.05, 0.2]


def tilted_force(kick, tilt, length):
    """Force per length of a steering magnet in the element frame."""
    cos_t, sin_t = np.cos(tilt), np.sin(tilt)
    return np.array([cos_t * kick[0] - sin_t * kick[1], sin_t * kick[0] + cos_t * kick[1]]) / length


def reference_steering(vec, force, length, beta0_sq, n_step=REFERENCE_STEPS):
    """Fine classical RK4 integration of the constant-force equations of motion."""
    step = length / n_step
    vec = np.array(vec, dtype=float)
    for _ in range(n_step):
        k1 = reference_rhs(vec, force, beta0_sq)
        k2 = reference_rhs(vec + 0.5 * step * k1, force, beta0_sq)
        k3 = reference_rhs(vec + 0.5 * step * k2, force, beta0_sq)
        k4 = reference_rhs(vec + step * k3, force, beta0_sq)
        vec = vec + step * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0
    return vec


def make_steering(backend, kick=STEERING_KICK, length=STEERING_LENGTH):
    return backend.Steering("T", length, kick[0], kick[1], tilt=STEERING_TILT)


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("backend", BACKENDS)
def test_thick_steering_matches_fine_rk4_reference(backend, method):
    out = configure(make_steering(backend), method).map_vector(VECTOR, STEP)
    ref = reference_steering(VECTOR, tilted_force(STEERING_KICK, STEERING_TILT, STEERING_LENGTH), STEERING_LENGTH, BETA0_SQ)
    assert_close(out, ref, STEERING_ATOL)


@pytest.mark.parametrize("step", [0.01, STEP, 0.7])
@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("backend", BACKENDS)
def test_thick_steering_one_shot_is_independent_of_step_and_method(backend, method, step):
    elem = configure(make_steering(backend), method)
    ref = configure(make_steering(backend), "symplectic4")
    assert_close(elem.map_vector(VECTOR, step), ref.map_vector(VECTOR, STEERING_LENGTH), STEERING_ATOL)
    cood = backend.Coordinate(VECTOR)
    assert_close(
        np.asarray(elem.transfer_matrix(cood, step)), np.asarray(ref.transfer_matrix(cood, STEERING_LENGTH)), STEERING_ATOL
    )


@pytest.mark.parametrize("kick", SMALL_KICKS)
@pytest.mark.parametrize("backend", BACKENDS)
def test_thick_steering_jacobian_is_exact_derivative_and_symplectic(backend, kick):
    elem = configure(make_steering(backend, (kick, -2.0 * kick)))
    cood = backend.Coordinate(VECTOR)
    mat = np.asarray(elem.transfer_matrix(cood, STEP))
    assert_close(mat, numerical_jacobian(lambda v: elem.map_vector(v, STEP), VECTOR), JACOBIAN_ATOL)
    form = symplectic_form()
    assert_close(mat.T @ form @ mat, form, SYMPLECTIC_ATOL)


@pytest.mark.parametrize("kick", SMALL_KICKS)
@pytest.mark.parametrize("backend", BACKENDS)
def test_thick_steering_small_kick_matches_reference(backend, kick):
    """Across the switch between the closed form and the drift-kick-drift fallback the map stays accurate."""
    elem = configure(make_steering(backend, (kick, -2.0 * kick)))
    force = tilted_force((kick, -2.0 * kick), STEERING_TILT, STEERING_LENGTH)
    ref = reference_steering(VECTOR, force, STEERING_LENGTH, BETA0_SQ)
    assert_close(elem.map_vector(VECTOR, STEP), ref, STEERING_ATOL)


def test_thick_steering_cpp_python_parity():
    outs = []
    for backend in BACKENDS:
        elem = configure(make_steering(backend))
        outs.append((elem.map_vector(VECTOR, STEP), np.asarray(elem.transfer_matrix(backend.Coordinate(VECTOR), STEP))))
    assert_close(outs[0][0], outs[1][0], STEERING_ATOL)
    assert_close(outs[0][1], outs[1][1], STEERING_ATOL)


@pytest.mark.parametrize("backend", BACKENDS)
def test_thick_steering_array_endpoint_matches_one_shot(backend):
    elem = configure(make_steering(backend))
    vecs = np.asarray(elem.map_vector_array(VECTOR, STEP, True))
    assert vecs.shape[1] > 2
    assert_close(vecs[:, -1], elem.map_vector(VECTOR, STEP), STEERING_ATOL)


@pytest.mark.parametrize("kick", LARGE_KICKS)
@pytest.mark.parametrize("backend", BACKENDS)
def test_thick_steering_large_kick_matches_reference(backend, kick):
    elem = configure(make_steering(backend, (kick, -0.5 * kick)))
    force = tilted_force((kick, -0.5 * kick), STEERING_TILT, STEERING_LENGTH)
    ref = reference_steering(VECTOR, force, STEERING_LENGTH, BETA0_SQ)
    assert_close(elem.map_vector(VECTOR, STEP), ref, STEERING_ATOL)
