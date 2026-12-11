# tests/test_envelope_ci.py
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

"""CI checks for the Envelope class (pytest counterpart of test_envelope_parity.ipynb)."""

from __future__ import annotations

import numpy as np
import pytest

import egret.cpp as cppegret
import egret.python as pyegret

from _ci_helpers import assert_close

COV = np.array([
    [5.0, -1.2, 0.35, 0.08],
    [-1.2, 0.68, -0.11, 0.05],
    [0.35, -0.11, 4.3, 0.9],
    [0.08, 0.05, 0.9, 0.55],
])
T_IN = np.array([[0.02, -0.01], [0.015, 0.018]])
UNCOUPLED = np.zeros((4, 4))
UNCOUPLED[0:2, 0:2] = np.array([[5.0, -0.3], [-0.3, 1.09 / 5.0]])
UNCOUPLED[2:4, 2:4] = np.array([[3.0, 0.1], [0.1, 1.01 / 3.0]])


@pytest.fixture(params=[pyegret, cppegret], ids=["pyegret", "cppegret"])
def backend(request):
    return request.param


def t_matrix(env) -> np.ndarray:
    attr = env.T_matrix
    return np.asarray(attr() if callable(attr) else attr, dtype=float)


def test_default_constructor_has_zero_coupling(backend):
    env = backend.Envelope()
    assert_close(env.T, np.zeros((2, 2)))
    assert_close(env.tau, 1.0)


def test_constructor_with_cov_and_t_keeps_its_inputs(backend):
    cov = COV.copy()
    env = backend.Envelope(cov=cov, s=10.0, T=T_IN.copy(), psix=0.2, psiy=-0.3)
    cov[0, 0] = 999.0
    assert_close(env.cov[0, 0], COV[0, 0], err_msg="cov follows the input array")
    assert_close(env.s, 10.0)
    assert_close(env.T, T_IN)
    assert_close(env.psix, 0.2)
    assert_close(env.psiy, -0.3)


def test_transfer_is_symplectic_map_of_the_covariance(backend):
    tmat = np.array([[1.0, 1.5, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 1.5], [0.0, 0.0, 0.0, 1.0]])
    env = backend.Envelope(cov=COV.copy(), s=10.0, T=T_IN.copy(), psix=0.2, psiy=-0.3)
    expected = tmat @ COV @ tmat.T
    env.transfer(tmat, 1.5)
    assert_close(env.cov, expected, atol=1.0e-10)
    assert_close(env.s, 11.5)


def test_t_matrix_is_identity_for_uncoupled_optics(backend):
    # Uncoupled optics: tau = 1 and T = 0, so the 4x4 transformation is the identity.
    env = backend.Envelope(cov=UNCOUPLED.copy(), s=0.0)
    assert_close(t_matrix(env), np.eye(4), atol=1.0e-12)


def test_copy_is_independent(backend):
    env = backend.Envelope(cov=COV.copy(), s=10.0, T=T_IN.copy(), psix=0.2, psiy=-0.3)
    copied = env.copy()
    assert copied is not env
    copied.transfer(np.eye(4), 1.0)
    assert_close(env.s, 10.0, err_msg="original changed by transfer of the copy")


def test_backends_agree_on_transfer_and_t_matrix():
    py = pyegret.Envelope(cov=COV.copy(), s=10.0, T=T_IN.copy(), psix=0.2, psiy=-0.3)
    cpp = cppegret.Envelope(cov=COV.copy(), s=10.0, T=T_IN.copy(), psix=0.2, psiy=-0.3)
    tmat = np.eye(4)
    tmat[0, 1] = 1.5
    py.transfer(tmat, 1.5)
    cpp.transfer(tmat, 1.5)
    assert_close(cpp.cov, py.cov, atol=1.0e-9)
    assert_close(t_matrix(cpp), t_matrix(py), atol=1.0e-9)


def coupled_matrix(angle: float, length: float, k: float) -> np.ndarray:
    """Transverse matrix of a thin-ish skew-rotated quadrupole followed by a drift (a coupled symplectic 4x4)."""
    rot = np.zeros((4, 4))
    cos, sin = np.cos(angle), np.sin(angle)
    rot[0, 0] = rot[1, 1] = rot[2, 2] = rot[3, 3] = cos
    rot[0, 2] = rot[1, 3] = sin
    rot[2, 0] = rot[3, 1] = -sin
    quad = np.eye(4)
    quad[1, 0], quad[3, 2] = -k * length, k * length
    drift = np.eye(4)
    drift[0, 1] = drift[2, 3] = length
    return drift @ rot.T @ quad @ rot


@pytest.mark.parametrize("angle", [0.3, 0.5, -0.4])
def test_phase_advance_of_coupled_transfer_is_path_independent_and_backends_agree(angle):
    """Regression: C++ Envelope::transfer used lazy Eigen expressions that read T and tau after they were updated."""
    steps = [coupled_matrix(angle, 0.5, 1.2), coupled_matrix(-0.6 * angle, 0.4, -0.9), coupled_matrix(0.2, 0.7, 0.8)]
    phases = {}
    for name, module in (("py", pyegret), ("cpp", cppegret)):
        stepwise = module.Envelope(cov=UNCOUPLED.copy())
        for tmat in steps:
            stepwise.transfer(tmat, 0.0)
        whole = module.Envelope(cov=UNCOUPLED.copy())
        whole.transfer(steps[2] @ steps[1] @ steps[0], 0.0)
        assert_close([stepwise.psix, stepwise.psiy], [whole.psix, whole.psiy], atol=1.0e-9, err_msg=f"{name} path independence")
        assert_close(stepwise.cov, whole.cov, atol=1.0e-9)
        phases[name] = (stepwise.psix, stepwise.psiy, stepwise.bu, stepwise.au, stepwise.bv, stepwise.av)
    assert_close(phases["cpp"], phases["py"], err_msg="backend parity of the coupled phase advance")


def exact_coupled_covariance(t_mat: np.ndarray, u_mat: np.ndarray, v_mat: np.ndarray) -> np.ndarray:
    """Covariance Sigma = R^-1 diag(U, V) R^-T of the eigenmode decomposition with the coupling matrix T."""
    tau = np.sqrt(1.0 - np.linalg.det(t_mat))
    t_adj = np.array([[t_mat[1, 1], -t_mat[0, 1]], [-t_mat[1, 0], t_mat[0, 0]]])
    rmat_inv = np.eye(4) * tau
    rmat_inv[0:2, 2:4] = t_adj
    rmat_inv[2:4, 0:2] = -t_mat
    block = np.zeros((4, 4))
    block[0:2, 0:2], block[2:4, 2:4] = u_mat, v_mat
    return rmat_inv @ block @ rmat_inv.T


def test_eigenmode_from_covariance_and_t_recovers_the_modes(backend):
    """Regression: the modes were scaled by sqrt(chi) instead of chi = 1 / (2 tau^2 - 1) (emittance not preserved)."""
    u_mat = np.array([[3.0, -1.0], [-1.0, 0.5]])
    v_mat = np.array([[2.0, 0.7], [0.7, 0.8]])
    cov = exact_coupled_covariance(T_IN, u_mat, v_mat)
    env = backend.Envelope(cov=cov, T=T_IN.copy())
    assert_close([env.bu, env.au, env.bv, env.av], [u_mat[0, 0], -u_mat[0, 1], v_mat[0, 0], -v_mat[0, 1]], atol=1.0e-10)


def test_copy_preserves_the_eigenmodes_after_a_coupled_transfer(backend):
    tmat = coupled_matrix(0.4, 0.5, 1.2)
    cov = np.diag([5.0, 0.2, 6.0, 2.0 / 3.0])  # emittances 1 and 2: the decomposition is unique
    env = backend.Envelope(cov=cov)
    env.transfer(tmat, 0.5)
    copied = env.copy()
    assert_close([copied.bu, copied.au, copied.bv, copied.av, copied.tau],
                 [env.bu, env.au, env.bv, env.av, env.tau], atol=1.0e-10)
    # det U and det V are the squared emittances (1 and 2) of the two modes: invariant under the symplectic transfer
    assert_close([env.bu * env.gu - env.au**2, env.bv * env.gv - env.av**2], [1.0, 4.0], atol=1.0e-10)
