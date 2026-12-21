# tests/test_fixed_delta_ci.py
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

"""Tests of the canonical_fixed_delta tracking method (Hamiltonian expanded only in the transverse variables).

The closed forms of the quadrupole and the combined-function dipole are checked against a direct integration of the
fixed-delta equations of motion (independent of the closed forms), against canonical_rigor (the difference must be of
third order in the amplitude for a quadrupole), for symplecticity and the Jacobian, and for C++/Python parity.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.integrate import solve_ivp

import egret.cpp as cppegret
import egret.python as pyegret
from egret.python.linear_magnet_util import rotation6

from _ci_helpers import assert_close, numerical_jacobian

BACKENDS = [cppegret, pyegret]
METHODS = ["midpoint", "rk4", "symplectic1", "symplectic2", "symplectic4"]
BEAM_ENERGY_EV = 1.0e9
ELECTRON_REST_ENERGY_EV = 510998.95
BETA0_SQ = 1.0 - (ELECTRON_REST_ENERGY_EV / BEAM_ENERGY_EV) ** 2
VECTOR = np.array([2.0e-3, 1.0e-3, -1.0e-3, -5.0e-4, 0.0, 1.0e-2])
DELTAS = [0.0, 1.0e-3, 1.0e-2, -2.0e-2]
STEP = 0.05
FINE_STEP = 0.005
ONE_SHOT_ATOL = 1.0e-14
REFERENCE_ATOL = 1.0e-12
JACOBIAN_ATOL = 1.0e-6
SYMPLECTIC_ATOL = 1.0e-12
SMALL_AMPLITUDE = 1.0e-3
CUBIC_RATIO_RANGE = (6.0, 10.0)
DELTA_INDEPENDENCE_FACTOR = 3.0
ERROR_FLOOR = 1.0e-14
DIRECTION = np.array([1.0, -0.7, 0.5, 0.3, 0.0, 0.0])
STATE_DIM = 6
ANGLE = 0.25
KINDS = ["quadrupole", "tilted_quadrupole", "defocusing_quadrupole", "dipole_k1", "dipole_hyperbolic"]


def make(backend, kind: str):
    """Element of the given kind with the beam energy set."""
    factories = {
        "quadrupole": lambda: backend.Quadrupole("Q", 0.5, 1.5),
        "tilted_quadrupole": lambda: backend.Quadrupole("Q", 0.5, 1.5, tilt=0.3, kick_x=1.0e-4, kick_y=-2.0e-4),
        "defocusing_quadrupole": lambda: backend.Quadrupole("Q", 0.5, -2.0),
        "dipole_k1": lambda: backend.Dipole("B", 0.5, ANGLE, 1.2),
        "dipole_hyperbolic": lambda: backend.Dipole("B", 0.5, ANGLE, -0.8),
        "dipole": lambda: backend.Dipole("B", 0.5, ANGLE, 0.0),
        "drift": lambda: backend.Drift("D", 0.7),
        "steering": lambda: backend.Steering("T", 0.4, 1.0e-3, -2.0e-3, tilt=0.2),
        "sextupole": lambda: backend.Sextupole("S", 0.3, 40.0),
        "octupole": lambda: backend.Octupole("O", 0.3, 2000.0),
    }
    elem = factories[kind]()
    elem.set_beam_energy(BEAM_ENERGY_EV)
    return elem


def configure(elem, method: str, integration: str = "symplectic4"):
    """Set the tracking and integration methods and return the element."""
    elem.set_tracking_method(method)
    elem.set_integration_method(integration)
    return elem


def fixed_delta_reference(vec: np.ndarray, length: float, curvature: float, k1: float) -> np.ndarray:
    """Direct integration of the fixed-delta equations of motion of an untilted quadrupole or combined dipole."""
    delta = vec[5]
    mom = np.sqrt(1.0 + 2.0 * delta + BETA0_SQ * delta**2)
    mom_d = (1.0 + BETA0_SQ * delta) / mom

    def rhs(_, state):
        x, px, y, py, _z = state
        return [
            px / mom,
            -(curvature**2 + k1) * x + curvature * (mom - 1.0),
            py / mom,
            k1 * y,
            1.0 - mom_d * (1.0 + curvature * x) - mom_d / (2.0 * mom**2) * (px**2 + py**2),
        ]

    sol = solve_ivp(rhs, (0.0, length), vec[:5], method="DOP853", rtol=1.0e-13, atol=1.0e-17)
    return np.append(sol.y[:, -1], delta)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("delta", DELTAS)
@pytest.mark.parametrize(
    "kind, curvature, k1",
    [
        ("quadrupole", 0.0, 1.5),
        ("defocusing_quadrupole", 0.0, -2.0),
        ("dipole_k1", ANGLE / 0.5, 1.2),
        ("dipole_hyperbolic", ANGLE / 0.5, -0.8),
    ],
)
def test_closed_form_matches_direct_integration(backend, kind, curvature, k1, delta):
    vec = VECTOR.copy()
    vec[5] = delta
    elem = configure(make(backend, kind), "canonical_fixed_delta")
    expected = fixed_delta_reference(vec, 0.5, curvature, k1)
    assert_close(elem.map_vector(vec, STEP), expected, atol=REFERENCE_ATOL)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("kind", KINDS)
def test_closed_form_ignores_step_and_integration_method(backend, kind):
    reference = configure(make(backend, kind), "canonical_fixed_delta").map_vector(VECTOR, STEP)
    ref_matrix = configure(make(backend, kind), "canonical_fixed_delta").transfer_matrix(backend.Coordinate(VECTOR))
    for method in METHODS:
        elem = configure(make(backend, kind), "canonical_fixed_delta", method)
        for ds in (0.5, STEP, FINE_STEP):
            assert_close(elem.map_vector(VECTOR, ds), reference, atol=ONE_SHOT_ATOL)
        assert_close(elem.transfer_matrix(backend.Coordinate(VECTOR), ds=FINE_STEP), ref_matrix, atol=ONE_SHOT_ATOL)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("kind", KINDS)
def test_jacobian_is_derivative_and_symplectic(backend, kind):
    elem = configure(make(backend, kind), "canonical_fixed_delta")
    tmat = np.array(elem.transfer_matrix(backend.Coordinate(VECTOR)))
    numerical = numerical_jacobian(lambda v: np.array(elem.map_vector(v, STEP)), VECTOR)
    assert_close(tmat, numerical, atol=JACOBIAN_ATOL)
    omega = np.zeros((STATE_DIM, STATE_DIM))
    for pair in range(STATE_DIM // 2):
        omega[2 * pair, 2 * pair + 1] = 1.0
        omega[2 * pair + 1, 2 * pair] = -1.0
    assert_close(tmat.T @ omega @ tmat, omega, atol=SYMPLECTIC_ATOL)


@pytest.mark.parametrize("backend", BACKENDS)
def test_tilted_quadrupole_is_rotated_untilted_one_without_coils(backend):
    tilt = 0.3
    tilted = configure(backend.Quadrupole("Q", 0.5, 1.5, tilt=tilt), "canonical_fixed_delta")
    plain = configure(backend.Quadrupole("Q", 0.5, 1.5), "canonical_fixed_delta")
    tilted.set_beam_energy(BEAM_ENERGY_EV)
    plain.set_beam_energy(BEAM_ENERGY_EV)
    rmat = rotation6(tilt)
    expected = rmat.T @ np.array(plain.map_vector(rmat @ VECTOR, STEP))
    assert_close(tilted.map_vector(VECTOR, STEP), expected, atol=ONE_SHOT_ATOL)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("k1", [0.0, 1.0e-14, 1.0e-9, 1.0e-4])
def test_vanishing_gradient_limit_has_no_cancellation(backend, k1):
    weak = configure(backend.Quadrupole("Q", 0.5, k1), "canonical_fixed_delta")
    drift = configure(backend.Quadrupole("Q", 0.5, 0.0), "canonical_fixed_delta")
    weak.set_beam_energy(BEAM_ENERGY_EV)
    drift.set_beam_energy(BEAM_ENERGY_EV)
    scale = max(k1, 1.0e-12)
    assert_close(weak.map_vector(VECTOR, STEP), drift.map_vector(VECTOR, STEP), atol=scale * 1.0e-2)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("kind", ["drift", "steering", "dipole"])
def test_drift_steering_and_bend_are_the_canonical_rigor_maps(backend, kind):
    fixed = configure(make(backend, kind), "canonical_fixed_delta")
    rigor = configure(make(backend, kind), "canonical_rigor")
    assert_close(fixed.map_vector(VECTOR, STEP), rigor.map_vector(VECTOR, STEP), atol=ONE_SHOT_ATOL)
    assert_close(
        fixed.transfer_matrix(backend.Coordinate(VECTOR)),
        rigor.transfer_matrix(backend.Coordinate(VECTOR)),
        atol=ONE_SHOT_ATOL,
    )


def difference_to_rigor(backend, kind: str, amplitude: float, delta: float) -> float:
    """Largest transverse difference between canonical_fixed_delta and a finely stepped canonical_rigor."""
    vec = amplitude * DIRECTION
    vec[5] = delta
    fixed = configure(make(backend, kind), "canonical_fixed_delta")
    rigor = configure(make(backend, kind), "canonical_rigor")
    return float(
        np.max(np.abs(np.array(fixed.map_vector(vec, FINE_STEP)) - np.array(rigor.map_vector(vec, FINE_STEP)))[:4])
    )


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("kind", ["quadrupole", "tilted_quadrupole", "sextupole", "octupole"])
@pytest.mark.parametrize("delta", [0.0, 1.0e-2])
def test_difference_to_rigor_is_cubic_in_the_amplitude(backend, kind, delta):
    large = difference_to_rigor(backend, kind, SMALL_AMPLITUDE, delta)
    small = difference_to_rigor(backend, kind, 0.5 * SMALL_AMPLITUDE, delta)
    assert large > ERROR_FLOOR
    assert CUBIC_RATIO_RANGE[0] < large / small < CUBIC_RATIO_RANGE[1]


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("kind", ["quadrupole", "tilted_quadrupole"])
def test_quadrupole_error_does_not_depend_on_delta(backend, kind):
    on_axis = difference_to_rigor(backend, kind, SMALL_AMPLITUDE, 0.0)
    off_momentum = difference_to_rigor(backend, kind, SMALL_AMPLITUDE, 2.0e-2)
    assert off_momentum < DELTA_INDEPENDENCE_FACTOR * on_axis + ERROR_FLOOR


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("kind", ["sextupole", "octupole"])
def test_stepped_multipole_converges_and_methods_agree(backend, kind):
    coarse = configure(make(backend, kind), "canonical_fixed_delta").map_vector(VECTOR, 0.05)
    fine = configure(make(backend, kind), "canonical_fixed_delta").map_vector(VECTOR, FINE_STEP)
    assert_close(coarse, fine, atol=1.0e-9)
    # RK4 integrates the fixed-delta equations of motion, so it agrees with the symplectic integrator far below the
    # difference to canonical_rigor
    large = 10.0 * SMALL_AMPLITUDE * DIRECTION
    large[5] = 1.0e-2
    rk4 = configure(make(backend, kind), "canonical_fixed_delta", "rk4").map_vector(large, FINE_STEP)
    sympl = configure(make(backend, kind), "canonical_fixed_delta", "symplectic4").map_vector(large, FINE_STEP)
    assert_close(rk4, sympl, atol=1.0e-10)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("kind", ["sextupole", "octupole"])
def test_stepped_multipole_jacobian_is_symplectic(backend, kind):
    elem = configure(make(backend, kind), "canonical_fixed_delta")
    tmat = np.array(elem.transfer_matrix(backend.Coordinate(VECTOR), ds=FINE_STEP))
    omega = np.zeros((STATE_DIM, STATE_DIM))
    for pair in range(STATE_DIM // 2):
        omega[2 * pair, 2 * pair + 1] = 1.0
        omega[2 * pair + 1, 2 * pair] = -1.0
    assert_close(tmat.T @ omega @ tmat, omega, atol=SYMPLECTIC_ATOL)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("kind", KINDS)
def test_arrays_end_on_the_one_shot_map(backend, kind):
    elem = configure(make(backend, kind), "canonical_fixed_delta")
    traj = np.array(elem.map_vector_array(VECTOR, 0.1, True))
    assert_close(traj[:, -1], elem.map_vector(VECTOR, 0.1), atol=ONE_SHOT_ATOL)
    assert_close(traj[:, 0], VECTOR, atol=ONE_SHOT_ATOL)
    tmats, _ = (
        elem.transfer_matrix_array(backend.Coordinate(VECTOR), ds=0.1, endpoint=True)
        if hasattr(elem, "transfer_matrix_array")
        else (None, None)
    )
    if tmats is not None:
        assert_close(np.array(tmats)[-1], elem.transfer_matrix(backend.Coordinate(VECTOR)), atol=ONE_SHOT_ATOL)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("kind", ["quadrupole", "tilted_quadrupole", "sextupole"])
def test_zero_length_element_is_a_thin_kick_as_in_rigor(backend, kind):
    factories = {
        "quadrupole": lambda: backend.Quadrupole("Q", 0.0, 0.3),
        "tilted_quadrupole": lambda: backend.Quadrupole("Q", 0.0, 0.3, tilt=0.3, kick_x=1.0e-4),
        "sextupole": lambda: backend.Sextupole("S", 0.0, 4.0),
    }
    fixed, rigor = factories[kind](), factories[kind]()
    for elem, method in ((fixed, "canonical_fixed_delta"), (rigor, "canonical_rigor")):
        elem.set_beam_energy(BEAM_ENERGY_EV)
        configure(elem, method)
    assert_close(fixed.map_vector(VECTOR, STEP), rigor.map_vector(VECTOR, STEP), atol=ONE_SHOT_ATOL)


@pytest.mark.parametrize("kind", KINDS + ["dipole", "drift", "steering", "sextupole", "octupole"])
@pytest.mark.parametrize("method", ["symplectic4", "rk4"])
def test_cpp_and_python_agree(kind, method):
    cpp = configure(make(cppegret, kind), "canonical_fixed_delta", method)
    py = configure(make(pyegret, kind), "canonical_fixed_delta", method)
    assert_close(cpp.map_vector(VECTOR, STEP), py.map_vector(VECTOR, STEP), atol=ONE_SHOT_ATOL)
    assert_close(
        cpp.transfer_matrix(cppegret.Coordinate(VECTOR)),
        py.transfer_matrix(pyegret.Coordinate(VECTOR)),
        atol=SYMPLECTIC_ATOL,
    )
    assert_close(cpp.map_vector_array(VECTOR, 0.1, True), py.map_vector_array(VECTOR, 0.1, True), atol=ONE_SHOT_ATOL)


@pytest.mark.parametrize("backend", BACKENDS)
def test_tracking_method_name_round_trip(backend):
    elem = backend.Quadrupole("Q", 0.5, 1.5)
    elem.tracking_method = "canonical_fixed_delta"
    assert elem.tracking_method == "canonical_fixed_delta"


@pytest.mark.parametrize("delta", DELTAS)
def test_fixed_delta_drift_is_the_zero_strength_closed_form(delta):
    from egret.python.fixed_delta_util import (
        FixedDeltaPlane,
        fixed_delta_drift_jacobian,
        fixed_delta_drift_map,
        fixed_delta_jacobian,
        fixed_delta_map,
    )

    vec = VECTOR.copy()
    vec[5] = delta
    plane = FixedDeltaPlane()
    assert_close(
        fixed_delta_drift_map(vec, 0.7, BETA0_SQ), fixed_delta_map(vec, 0.7, BETA0_SQ, plane, plane), atol=ONE_SHOT_ATOL
    )
    assert_close(
        fixed_delta_drift_jacobian(vec, 0.7, BETA0_SQ),
        fixed_delta_jacobian(vec, 0.7, BETA0_SQ, plane, plane),
        atol=ONE_SHOT_ATOL,
    )
