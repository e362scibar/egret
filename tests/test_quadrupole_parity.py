# ---
# jupyter:
#   jupytext:
#     cell_metadata_filter: -all
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.3
#   kernelspec:
#     display_name: egret
#     language: python
#     name: python3
# ---

# %% [markdown]
# tests/test_quadrupole_parity.py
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


# %% [markdown]
# # Quadrupole parity test (`pyegret` vs `cppegret`)
#
# This notebook verifies `Quadrupole` behavior parity between:
# - `egret.python.Quadrupole` (pure-Python reference)
# - `egret.cpp.Quadrupole` (C++ backend wrapper)
#
# Each result is also checked against the analytic map of a focusing (`k1 > 0`) or defocusing (`k1 < 0`)
# quadrupole in canonical coordinates `[x, px, y, py, z, delta]`, with tilt and offset conventions as implemented.
# The strict second-order Hamiltonian `H = (px^2 + py^2)/2 + k1 (x^2 - y^2)/2` gives no chromaticity: the map
# does not depend on `delta`, and `z` and `delta` pass through unchanged.
# Synthetic fixtures are used (no SPring-8-II lattice).

# %%
from __future__ import annotations

import sys

import matplotlib

# Plain `python` runs must not open plot windows; Jupyter (IPython loaded) keeps its inline backend.
if "IPython" not in sys.modules:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

import egret.python as _pyegret
import egret.cpp as _cppegret
from _ci_helpers import canonical2_backend

# These checks compare closed-form strict second-order maps, so the backends start with canonical2 tracking.
pyegret = canonical2_backend(_pyegret)
cppegret = canonical2_backend(_cppegret)


def with_method(elem, method):
    """Set the integration method of an element and return it, for use in a call chain."""
    elem.set_integration_method(method)
    return elem

try:
    from IPython.display import display
except Exception:  # pragma: no cover - fallback for non-IPython execution
    def display(obj):
        print(obj)


# %%
LENGTH = 0.5
K1 = 0.8
ATOL = 1.0e-12
METHODS = ("midpoint", "rk4", "symplectic1", "symplectic2", "symplectic4")
Z0 = -0.02
DELTA0 = 3.0e-4
COORD_VECTOR = np.array([1.0e-3, 2.0e-4, -5.0e-4, 1.0e-4, Z0, DELTA0])  # x, px, y, py, z, delta
S0 = 0.25
STATE_DIM = 6
DX = 1.0e-3
DY = -2.0e-3
KICK_X = 4.0e-4
KICK_Y = -3.0e-4
COV = np.zeros((4, 4))
COV[0:2, 0:2] = np.array([[5.0, -0.3], [-0.3, 1.09 / 5.0]])
COV[2:4, 2:4] = np.array([[3.0, 0.1], [0.1, 1.01 / 3.0]])
DISP_VECTOR = np.array([2.0e-4, -1.0e-4, 5.0e-5, 1.0e-4, 3.0e-5, 0.0])  # eta_x, eta_px, eta_y, eta_py, eta_z, 0


def quad_matrix(length: float, k1: float) -> np.ndarray:
    # Transfer matrix of a quadrupole in the untilted frame (k1 > 0 focuses in x); z and delta pass through.
    tmat = np.eye(STATE_DIM)
    if k1 == 0.0:
        tmat[0, 1] = length
        tmat[2, 3] = length
        return tmat
    sqrtk = np.sqrt(abs(k1))
    psi = sqrtk * length
    mf = np.array([[np.cos(psi), np.sin(psi) / sqrtk], [-sqrtk * np.sin(psi), np.cos(psi)]])
    md = np.array([[np.cosh(psi), np.sinh(psi) / sqrtk], [sqrtk * np.sinh(psi), np.cosh(psi)]])
    if k1 > 0.0:
        tmat[0:2, 0:2], tmat[2:4, 2:4] = mf, md
    else:
        tmat[0:2, 0:2], tmat[2:4, 2:4] = md, mf
    return tmat


def make_quad(module, k1: float = K1, length: float = LENGTH, **kwargs):
    return module.Quadrupole("Q", length, k1, **kwargs)


def make_coordinate(module, vector: np.ndarray = COORD_VECTOR, delta: float | None = None):
    state = vector.copy()
    if delta is not None:
        state[5] = delta
    return module.Coordinate(state, S0)


def assert_close(left, right, atol: float = ATOL, err_msg: str = "") -> None:
    np.testing.assert_allclose(np.asarray(left, dtype=float), np.asarray(right, dtype=float),
                               atol=atol, rtol=0.0, err_msg=err_msg)


def plot_profile_parity(k_values: np.ndarray, py_r12: np.ndarray, cpp_r12: np.ndarray, title: str) -> None:
    fig, ax = plt.subplots(figsize=(7.0, 4.0))
    ax.plot(k_values, py_r12, "o-", label="pyegret")
    ax.plot(k_values, cpp_r12, "x--", label="cppegret")
    ax.set_title(title)
    ax.set_xlabel("k1 [1/m^2]")
    ax.set_ylabel("R12 [m]")
    ax.legend()
    ax.grid(alpha=0.3)


# %% [markdown]
# ## Case 1: constructor parity, attributes, `k1` setter, and `copy()` independence

# %%
py_q = pyegret.Quadrupole("Q", LENGTH, K1, dx=DX, dy=DY, ds=0.1, tilt=0.2, info="quad")
cpp_q = cppegret.Quadrupole("Q", LENGTH, K1, dx=DX, dy=DY, ds=0.1, tilt=0.2, info="quad")

for name, expected in {"length": LENGTH, "k1": K1, "dx": DX, "dy": DY, "ds": 0.1, "tilt": 0.2}.items():
    assert_close(getattr(py_q, name), expected, err_msg=f"py {name}")
    assert_close(getattr(cpp_q, name), expected, err_msg=f"cpp {name}")
assert py_q.info == cpp_q.info == "quad"

py_copy = py_q.copy()
cpp_copy = cpp_q.copy()
assert_close(py_copy.k1, K1)
assert_close(cpp_copy.k1, K1)

py_copy.k1 = -0.3
cpp_copy.k1 = -0.3
assert_close(py_q.k1, K1, err_msg="py original changed by copy")
assert_close(cpp_q.k1, K1, err_msg="cpp original changed by copy")
# The fixture carries tilt = 0.2 and the longitudinal offset ds = 0.1 (transfer matrix D(-ds) M D(ds)), so the
# reference is a freshly built quadrupole with the same tilt and ds.
assert_close(py_copy.transfer_matrix(), pyegret.Quadrupole("Q", LENGTH, -0.3, ds=0.1, tilt=0.2).transfer_matrix(), err_msg="py copy k1 setter")
assert_close(cpp_copy.transfer_matrix(), cppegret.Quadrupole("Q", LENGTH, -0.3, ds=0.1, tilt=0.2).transfer_matrix(), err_msg="cpp copy k1 setter")
print("Case 1 passed: constructor parity, attributes, k1 setter, and copy independence")


# %% [markdown]
# ## Case 2: transfer matrix parity and analytic form (focusing, defocusing, and drift)
#
# Let $L$ be the length, $k_1$ the normalized gradient, $\kappa = \sqrt{|k_1|}$, and $\psi = \kappa L$.
# With no tilt, the transverse $4 \times 4$ block of the $6 \times 6$ transfer matrix acts on $(x, p_x, y, p_y)$ and is
# block-diagonal (the $z$ and $\delta$ rows and columns are the identity):
#
# $$
# M = \begin{pmatrix} M_x & 0 \\ 0 & M_y \end{pmatrix}
# $$
#
# For $k_1 > 0$ (focusing in $x$, defocusing in $y$):
#
# $$
# M_x = \begin{pmatrix} \cos\psi & \dfrac{\sin\psi}{\kappa} \\ -\kappa \sin\psi & \cos\psi \end{pmatrix},
# \qquad
# M_y = \begin{pmatrix} \cosh\psi & \dfrac{\sinh\psi}{\kappa} \\ \kappa \sinh\psi & \cosh\psi \end{pmatrix}
# $$
#
# For $k_1 < 0$ (defocusing in $x$, focusing in $y$), the two planes swap roles:
#
# $$
# M_x = \begin{pmatrix} \cosh\psi & \dfrac{\sinh\psi}{\kappa} \\ \kappa \sinh\psi & \cosh\psi \end{pmatrix},
# \qquad
# M_y = \begin{pmatrix} \cos\psi & \dfrac{\sin\psi}{\kappa} \\ -\kappa \sin\psi & \cos\psi \end{pmatrix}
# $$
#
# For $k_1 = 0$ the element is a drift, $M_x = M_y = \begin{pmatrix} 1 & L \\ 0 & 1 \end{pmatrix}$.

# %%
for k1 in (K1, -K1, 0.0):
    py_tmat = make_quad(pyegret, k1).transfer_matrix()
    cpp_tmat = make_quad(cppegret, k1).transfer_matrix()
    assert_close(py_tmat, quad_matrix(LENGTH, k1), err_msg=f"py analytic k1={k1}")
    assert_close(cpp_tmat, quad_matrix(LENGTH, k1), err_msg=f"cpp analytic k1={k1}")
    assert_close(cpp_tmat, py_tmat, err_msg=f"parity k1={k1}")

for module in (pyegret, cppegret):
    for method in METHODS:
        assert_close(with_method(make_quad(module), method).transfer_matrix(make_coordinate(module), 0.1),
                     quad_matrix(LENGTH, K1), err_msg=f"{module.__name__} method={method}")
print("Case 2 passed: transfer matrix parity, analytic form, and integration method independence")


# %% [markdown]
# ## Case 3: no chromaticity (the map does not depend on `delta`)
#
# The strict second-order Hamiltonian has no $1/(1+\delta)$ factor, so the transfer matrix is identical at every
# $\delta$: $M(\delta) = M(0)$.

# %%
for delta in (1.0e-3, -2.0e-3, 2.0e-2):
    py_tmat = make_quad(pyegret).transfer_matrix(make_coordinate(pyegret, delta=delta))
    cpp_tmat = make_quad(cppegret).transfer_matrix(make_coordinate(cppegret, delta=delta))
    assert_close(py_tmat, quad_matrix(LENGTH, K1), err_msg=f"py delta={delta}")
    assert_close(cpp_tmat, quad_matrix(LENGTH, K1), err_msg=f"cpp delta={delta}")
    assert_close(cpp_tmat, py_tmat, err_msg=f"parity delta={delta}")
print("Case 3 passed: the transfer matrix does not depend on delta (no chromaticity)")


# %% [markdown]
# ## Case 4: tilt convention (tilt = pi is the identity; tilt = pi/2 swaps the planes)
#
# Let $\theta$ be the `tilt`, $c = \cos\theta$, $s = \sin\theta$, and let $M_0 = \mathrm{diag}(M_x, M_y)$
# be the untilted matrix from Case 2 (for the same $k_1$). The rotation matrix in $(x, p_x, y, p_y)$ is
#
# $$
# R(\theta) = \begin{pmatrix} c\,I_2 & s\,I_2 \\ -s\,I_2 & c\,I_2 \end{pmatrix},
# $$
#
# and the tilted transfer matrix is
#
# $$
# M(\theta) = R(\theta)^{\mathsf{T}} \, M_0 \, R(\theta).
# $$
#
# Expanded in $2 \times 2$ blocks:
#
# $$
# M(\theta) = \begin{pmatrix} c^2 M_x + s^2 M_y & cs\,(M_x - M_y) \\ cs\,(M_x - M_y) & s^2 M_x + c^2 M_y \end{pmatrix}
# $$
#
# Checks against the convention:
# - $\theta = 0$: $R = I$, so the rotation is skipped and $M = M_0$.
# - $\theta = \pi$: $c = -1$, $s = 0$, so $M = M_0$ (identity).
# - $\theta = \pi/2$: $c = 0$, $s = 1$, so $M = \mathrm{diag}(M_y, M_x)$, which is the $-k_1$ matrix.
# - $\theta = \pi/4$: $c = s = 1/\sqrt{2}$, so the off-diagonal blocks become $\tfrac{1}{2}(M_x - M_y)$ (skew quadrupole).

# %%
for module in (pyegret, cppegret):
    tilt_pi = make_quad(module, tilt=np.pi).transfer_matrix()
    tilt_half = make_quad(module, tilt=np.pi / 2).transfer_matrix()
    assert_close(tilt_pi, quad_matrix(LENGTH, K1), err_msg=f"{module.__name__} tilt pi")
    assert_close(tilt_half, quad_matrix(LENGTH, -K1), err_msg=f"{module.__name__} tilt pi/2")

py_skew = make_quad(pyegret, tilt=np.pi / 4).transfer_matrix()
cpp_skew = make_quad(cppegret, tilt=np.pi / 4).transfer_matrix()
assert_close(cpp_skew, py_skew, err_msg="parity skew quadrupole (tilt pi/4)")
print("Case 4 passed: tilt pi is the identity, tilt pi/2 swaps the planes, and skew matrices agree")


# %% [markdown]
# ## Case 5: transfer matrix array parity along the element (N-first layout)
#
# The transfer matrix at a position $s \in [0, L]$ inside the element has the form of Case 2 with $L$ replaced by $s$:
# $$
# M(s) = M(s,\, k_1), \qquad \psi(s) = \sqrt{|k_1|}\, s
# $$
# At $s = L$ this reduces to the matrix of Case 2.

# %%
py_arr, py_s = make_quad(pyegret).transfer_matrix_array(make_coordinate(pyegret), ds=0.125, endpoint=True)
cpp_arr, cpp_s = make_quad(cppegret).transfer_matrix_array(make_coordinate(cppegret), ds=0.125, endpoint=True)
assert np.asarray(py_arr).shape == np.asarray(cpp_arr).shape == (len(py_s), STATE_DIM, STATE_DIM)
assert_close(py_s, cpp_s, err_msg="array s")
assert_close(py_arr, cpp_arr, err_msg="tmat array parity")
for k, s_val in enumerate(py_s):
    if s_val > 0.0:
        assert_close(np.asarray(py_arr)[k], quad_matrix(s_val, K1), err_msg=f"analytic at s={s_val}")
print("Case 5 passed: transfer matrix array parity and partial-length analytic form")


# %% [markdown]
# ## Case 6: coordinate transfer parity, analytic map, and offsets
#
# With the element offset $o = (d_x, 0, d_y, 0, 0, 0)^{\mathsf{T}}$, where $d_x$ and $d_y$ are `dx` and `dy`, the coordinate map is
# $$
# z_{\mathrm{out}} = M\,(z_{\mathrm{in}} - o) + o
# $$
# The offset is removed, the centred map is applied, and the offset is restored. Without offsets, $o = 0$.

# %%
offset = np.array([DX, 0.0, DY, 0.0, 0.0, 0.0])
expected_vector = quad_matrix(LENGTH, K1) @ (COORD_VECTOR - offset) + offset

py_out, _, _ = make_quad(pyegret, dx=DX, dy=DY).transfer(make_coordinate(pyegret))
cpp_out, _, _ = make_quad(cppegret, dx=DX, dy=DY).transfer(make_coordinate(cppegret))
assert_close(py_out.vector, expected_vector, err_msg="py coordinate with offsets")
assert_close(cpp_out.vector, expected_vector, err_msg="cpp coordinate with offsets")
assert_close(cpp_out.vector, py_out.vector, err_msg="parity coordinate with offsets")
assert_close(cpp_out.s, S0 + LENGTH, err_msg="output s")
assert_close(cpp_out.z, Z0, err_msg="output z")
assert_close(cpp_out.delta, DELTA0, err_msg="output delta equals input delta")

py_plain, _, _ = make_quad(pyegret).transfer(make_coordinate(pyegret))
cpp_plain, _, _ = make_quad(cppegret).transfer(make_coordinate(cppegret))
assert_close(cpp_plain.vector, quad_matrix(LENGTH, K1) @ COORD_VECTOR, err_msg="parity without offsets")
assert_close(cpp_plain.vector, py_plain.vector, err_msg="parity without offsets (python)")
print("Case 6 passed: coordinate transfer parity and offset map")


# %% [markdown]
# ## Case 7: envelope and dispersion transfer parity
#
# Covariance (envelope) and dispersion transfer:
# $$
# \Sigma_{\mathrm{out}} = M_{4\times 4}\,\Sigma_{\mathrm{in}}\,M_{4\times 4}^{\mathsf{T}}, \qquad
# \eta_{\mathrm{out}} = M\,\eta_{\mathrm{in}} + \frac{\partial z_{\mathrm{out}}}{\partial \delta}
# $$
# The map does not depend on $\delta$ (no chromaticity), so the additive term vanishes and the dispersion
# $(\eta_x, \eta_{p_x}, \eta_y, \eta_{p_y}, \eta_z, 0)$ is transported by the transfer matrix alone.

# %%
tmat_quad = quad_matrix(LENGTH, K1)
expected_cov = tmat_quad[:4, :4] @ COV @ tmat_quad[:4, :4].T
py_env = pyegret.Envelope(cov=COV.copy(), s=S0)
cpp_env = cppegret.Envelope(cov=COV.copy(), s=S0)
_, py_env_out, _ = make_quad(pyegret).transfer(make_coordinate(pyegret), py_env)
_, cpp_env_out, _ = make_quad(cppegret).transfer(make_coordinate(cppegret), cpp_env)
assert_close(py_env_out.cov, expected_cov, atol=1.0e-10, err_msg="py envelope analytic")
assert_close(cpp_env_out.cov, expected_cov, atol=1.0e-10, err_msg="cpp envelope analytic")
assert_close(cpp_env_out.cov, py_env_out.cov, atol=1.0e-10, err_msg="parity envelope")

py_disp_in = pyegret.Dispersion(DISP_VECTOR.copy(), S0)
cpp_disp_in = cppegret.Dispersion(DISP_VECTOR.copy(), S0)
_, _, py_disp_out = make_quad(pyegret).transfer(make_coordinate(pyegret), None, py_disp_in)
_, _, cpp_disp_out = make_quad(cppegret).transfer(make_coordinate(cppegret), None, cpp_disp_in)
assert_close(py_disp_out.vector, tmat_quad @ DISP_VECTOR, atol=1.0e-9, err_msg="py dispersion analytic")
assert_close(cpp_disp_out.vector, tmat_quad @ DISP_VECTOR, atol=1.0e-9, err_msg="cpp dispersion analytic")
assert_close(cpp_disp_out.vector, py_disp_out.vector, err_msg="parity dispersion")
print("Case 7 passed: envelope and dispersion transfer parity")


# %% [markdown]
# ## Case 8: transfer from inside the quadrupole and the zero-length identity
#
# Starting at $s_{\mathrm{in}}$ inside the element, only the remaining length is traversed:
# $$
# M_{\mathrm{rest}} = M(L - s_{\mathrm{in}},\, k_1)
# $$
# For $L = 0$, $M = I$, so the coordinate is unchanged.

# %%
S_INSIDE = 0.2
remaining = LENGTH - S_INSIDE
py_mid = make_quad(pyegret).transfer_matrix_from_s(S_INSIDE, make_coordinate(pyegret))
cpp_mid = make_quad(cppegret).transfer_matrix_from_s(S_INSIDE, make_coordinate(cppegret))
assert_close(py_mid, quad_matrix(remaining, K1), err_msg="py transfer_matrix_from_s analytic")
assert_close(cpp_mid, quad_matrix(remaining, K1), err_msg="cpp transfer_matrix_from_s analytic")

py_zero, _, _ = pyegret.Quadrupole("Z", 0.0, K1).transfer(make_coordinate(pyegret))
cpp_zero, _, _ = cppegret.Quadrupole("Z", 0.0, K1).transfer(make_coordinate(cppegret))
assert_close(py_zero.vector, COORD_VECTOR, err_msg="py zero-length identity")
assert_close(cpp_zero.vector, COORD_VECTOR, err_msg="cpp zero-length identity")
print("Case 8 passed: transfer from inside the element and zero-length identity")


# %% [markdown]
# ## Case 9: steering kick realized by a magnetic-center offset (k1 != 0) or a distributed dipole kick (k1 = 0)
#
# For k1 != 0 the kick is produced by offsetting the magnetic center by c = -B^-1 kick, where B is the
# (px, py) x (x, y) block of the transfer matrix. An on-axis particle then leaves with the momentum change +kick.
# For k1 = 0 the kick is distributed over the length: x += kick * L / 2 and px += kick.
# The kick is a canonical momentum kick that does not depend on delta, as for Steering and NonlinearMultipole; the
# derived angle xp = px / (1 + delta) scales with momentum.
# All failures are collected so that the rest of the notebook runs.
#
# Let $\theta = (\theta_x, \theta_y)$ be the kick and let $B$ be the $(p_x, p_y)$-by-$(x, y)$ block of $M$. Subscripts $1$ to $4$ denote $x, p_x, y, p_y$.
# $$
# B = \begin{pmatrix} M_{21} & M_{23} \\ M_{41} & M_{43} \end{pmatrix}, \qquad
# c = -B^{-1}\,\theta, \qquad o = (c_x, 0, c_y, 0, 0, 0)^{\mathsf{T}}
# $$
# The exit map is $z_{\mathrm{out}} = M\,(z_{\mathrm{in}} - o) + o$. For an on-axis particle the exit momentum is $\theta_{\mathrm{out}} = -Bc = \theta$.
#
# For $k_1 = 0$ the kick is distributed along the element:
# $$
# x_{\mathrm{out}} = x_{\mathrm{in}} + L\,p_{x,\mathrm{in}} + \frac{L}{2}\,\theta_x, \qquad p_{x,\mathrm{out}} = p_{x,\mathrm{in}} + \theta_x
# $$
# and likewise for $y$ with $\theta_y$.
#
# For $\delta \neq 0$ the on-axis exit momentum is still $\theta$ (the map does not depend on $\delta$), so the derived angle is $\theta/(1+\delta)$.

# %%
def expected_steered(k1: float, vector: np.ndarray) -> np.ndarray:
    kick = np.array([KICK_X, KICK_Y])
    if k1 == 0.0:
        return quad_matrix(LENGTH, 0.0) @ vector + np.array([0.5 * KICK_X * LENGTH, KICK_X,
                                                             0.5 * KICK_Y * LENGTH, KICK_Y, 0.0, 0.0])
    tmat = quad_matrix(LENGTH, k1)
    block = np.array([[tmat[1, 0], tmat[1, 2]], [tmat[3, 0], tmat[3, 2]]])
    c = -np.linalg.solve(block, kick)
    offset = np.array([c[0], 0.0, c[1], 0.0, 0.0, 0.0])
    return tmat @ (vector - offset) + offset


failures = []
for k1 in (K1, -K1, 0.0):
    for module in (pyegret, cppegret):
        try:
            quad = module.Quadrupole("Q", LENGTH, k1, kick_x=KICK_X, kick_y=KICK_Y)
            out, _, _ = quad.transfer(make_coordinate(module))
            assert_close(out.vector, expected_steered(k1, COORD_VECTOR),
                         err_msg=f"{module.__name__} steered transfer k1={k1}")
        except Exception as exc:
            failures.append(f"steering kick k1={k1} [{module.__name__}]: {type(exc).__name__}: {exc}")

# On-axis particle at a non-zero delta. The map does not depend on delta, so the exit momentum is the kick and the
# derived angle is kick / (1 + delta).
DELTA_TEST = 2.0e-3
for k1 in (K1, -K1, 0.0):
    for module in (pyegret, cppegret):
        try:
            quad = module.Quadrupole("Q", LENGTH, k1, kick_x=KICK_X, kick_y=KICK_Y)
            on_axis = np.zeros(STATE_DIM)
            on_axis[5] = DELTA_TEST
            out, _, _ = quad.transfer(module.Coordinate(on_axis, S0))
            assert_close([out.px, out.py], [KICK_X, KICK_Y], err_msg=f"{module.__name__} on-axis momentum k1={k1}")
            assert_close([out.xp, out.yp], np.array([KICK_X, KICK_Y]) / (1.0 + DELTA_TEST),
                         err_msg=f"{module.__name__} on-axis angle k1={k1}")
        except Exception as exc:
            failures.append(f"on-axis kick k1={k1} [{module.__name__}]: {type(exc).__name__}: {exc}")
if failures:
    raise AssertionError("\n".join(failures))
print("Case 9 passed: steering kick by offset (k1 != 0) and distributed kick (k1 = 0) in both backends")


# %% [markdown]
# ## Case 10: k1 sweep plot of R12 for both backends
#
# The plotted quantity is the $(x, x')$ element $R_{12}$ of $M$:
# $$
# R_{12}(k_1) = \begin{cases}
# \dfrac{\sin(\sqrt{k_1}\,L)}{\sqrt{k_1}} & k_1 > 0 \\
# L & k_1 = 0 \\
# \dfrac{\sinh(\sqrt{-k_1}\,L)}{\sqrt{-k_1}} & k_1 < 0
# \end{cases}
# $$

# %%
K_VALUES = np.linspace(-0.4, 0.4, 9)
py_r12 = np.array([make_quad(pyegret, k1).transfer_matrix()[0, 1] for k1 in K_VALUES])
cpp_r12 = np.array([make_quad(cppegret, k1).transfer_matrix()[0, 1] for k1 in K_VALUES])
assert_close(cpp_r12, py_r12, err_msg="R12 over k1 range")
plot_profile_parity(K_VALUES, py_r12, cpp_r12, "Case 10 R12 parity over k1")
print("Case 10 passed: R12 parity over the k1 sweep")


# %% [markdown]
# ## Case 11: kick properties, steering strength k0 = -kick / length, `copy()`, and unknown keywords
#
# The steering strength and the kick are related by
# $$
# k_{0,x} = -\frac{\theta_x}{L}, \qquad k_{0,y} = -\frac{\theta_y}{L}, \qquad\text{so}\qquad \theta_x = -k_{0,x}\,L
# $$
# Setting $k_{0,x}$ updates the kick accordingly, as the test checks.

# %%
for module in (pyegret, cppegret):
    quad = module.Quadrupole("Q", LENGTH, K1, kick_x=KICK_X, kick_y=KICK_Y)
    assert_close(quad.kick_x, KICK_X, err_msg=f"{module.__name__} kick_x")
    assert_close(quad.kick_y, KICK_Y, err_msg=f"{module.__name__} kick_y")
    assert_close(quad.k0x, -KICK_X / LENGTH, err_msg=f"{module.__name__} k0x")
    assert_close(quad.k0y, -KICK_Y / LENGTH, err_msg=f"{module.__name__} k0y")

    quad.k0x = 0.02
    assert_close(quad.kick_x, -0.02 * LENGTH, err_msg=f"{module.__name__} kick_x after k0x setter")

    copied = quad.copy()
    assert_close(copied.kick_x, -0.02 * LENGTH, err_msg=f"{module.__name__} copy kick_x")
    assert_close(copied.kick_y, KICK_Y, err_msg=f"{module.__name__} copy kick_y")

    try:
        module.Quadrupole("Q", LENGTH, K1, bogus=1.0)
    except TypeError:
        pass
    else:
        raise AssertionError(f"{module.__name__}: unknown keyword accepted")
print("Case 11 passed: kick properties, k0 relation, copy, and unknown keyword rejection")


# %% [markdown]
# ## Case 12: `set_steering` on both backends (`None` leaves a kick unchanged)

# %%
for module in (pyegret, cppegret):
    steer = module.Quadrupole("Q", LENGTH, K1, kick_x=KICK_X, kick_y=KICK_Y)
    steer.set_steering(kick_x=5.0e-4)
    assert_close(steer.kick_x, 5.0e-4, err_msg=f"{module.__name__} set_steering kick_x only")
    assert_close(steer.kick_y, KICK_Y, err_msg=f"{module.__name__} set_steering leaves kick_y")

    steer.set_steering(kick_y=7.0e-4)
    assert_close(steer.kick_x, 5.0e-4, err_msg=f"{module.__name__} set_steering leaves kick_x")
    assert_close(steer.kick_y, 7.0e-4, err_msg=f"{module.__name__} set_steering kick_y only")

    steer.set_steering()
    assert_close(steer.kick_x, 5.0e-4, err_msg=f"{module.__name__} set_steering with no arguments")
    assert_close(steer.kick_y, 7.0e-4, err_msg=f"{module.__name__} set_steering with no arguments")

    steer.set_steering(-1.0e-4, -2.0e-4)
    assert_close(steer.kick_x, -1.0e-4, err_msg=f"{module.__name__} set_steering both kicks")
    assert_close(steer.kick_y, -2.0e-4, err_msg=f"{module.__name__} set_steering both kicks (y)")
print("Case 12 passed: set_steering updates only the kicks that are given, in both backends")


# %% [markdown]
# ## Case 13: transfer matrix is independent of the kick; the kick enters only the affine part
#
# The transfer matrix of the quadrupole does not depend on the kick: the kick is realized by a constant
# magnetic-center offset (k1 != 0) or by a constant distributed dipole kick (k1 = 0), so it only adds
# an affine term to the map. The transfer matrix is therefore identical with and without the kick.
#
# The map is affine in the kick:
# $$
# z_{\mathrm{out}} = M\,z_{\mathrm{in}} + b(\theta), \qquad \frac{\partial M}{\partial \theta} = 0
# $$
# Here $b(\theta)$ is the affine term: $b = (I - M)\,o$ with $o = (c_x, 0, c_y, 0, 0, 0)^{\mathsf{T}}$ for $k_1 \neq 0$, and the distributed-kick term of Case 14 for $k_1 = 0$.

# %%
for module in (pyegret, cppegret):
    kicked = module.Quadrupole("Q", LENGTH, K1, kick_x=KICK_X, kick_y=KICK_Y)
    plain = module.Quadrupole("Q", LENGTH, K1)
    assert_close(kicked.transfer_matrix(), plain.transfer_matrix(), err_msg=f"{module.__name__} tmat with kick")
    assert_close(kicked.transfer_matrix(), quad_matrix(LENGTH, K1), err_msg=f"{module.__name__} tmat analytic")
    tmat_array, _ = kicked.transfer_matrix_array(make_coordinate(module), ds=0.125, endpoint=True)
    tmat_plain, _ = plain.transfer_matrix_array(make_coordinate(module), ds=0.125, endpoint=True)
    assert_close(tmat_array, tmat_plain, err_msg=f"{module.__name__} tmat array with kick")
print("Case 13 passed: transfer matrices are identical with and without the kick")


# %% [markdown]
# ## Case 14: transfer_array with the kick; the end point equals the single transfer; analytic along s
#
# Along the element the map is
# $$
# z(s) = M(s)\,(z_{\mathrm{in}} - o) + o + b(s)
# $$
# - For $k_1 \neq 0$: $o = (d_x, 0, d_y, 0, 0, 0)^{\mathsf{T}} + (c_x, 0, c_y, 0, 0, 0)^{\mathsf{T}}$ (element offset plus kick offset from Case 9) and $b(s) = 0$.
# - For $k_1 = 0$: $o = (d_x, 0, d_y, 0, 0, 0)^{\mathsf{T}}$ and
# $$
# b(s) = \left(\frac{\theta_x}{2L}\,s^2,\ \frac{\theta_x}{L}\,s,\ \frac{\theta_y}{2L}\,s^2,\ \frac{\theta_y}{L}\,s\right)^{\mathsf{T}}
# $$
#
# The end point $z(L)$ equals the single transfer.

# %%
def expected_array(k1: float, vector: np.ndarray, s_values: np.ndarray) -> np.ndarray:
    kick = np.array([KICK_X, KICK_Y])
    rows = []
    for s_val in s_values:
        if k1 == 0.0:
            kappa = kick / LENGTH
            rows.append(quad_matrix(s_val, 0.0) @ vector
                        + np.array([0.5 * kappa[0] * s_val**2, kappa[0] * s_val,
                                    0.5 * kappa[1] * s_val**2, kappa[1] * s_val, 0.0, 0.0]))
        else:
            tmat_full = quad_matrix(LENGTH, k1)
            block = np.array([[tmat_full[1, 0], tmat_full[1, 2]], [tmat_full[3, 0], tmat_full[3, 2]]])
            c = -np.linalg.solve(block, kick)
            offset = np.array([c[0], 0.0, c[1], 0.0, 0.0, 0.0])
            rows.append(quad_matrix(s_val, k1) @ (vector - offset) + offset)
    return np.array(rows).T


failures = []
for k1 in (K1, 0.0):
    for module in (pyegret, cppegret):
        try:
            quad = module.Quadrupole("Q", LENGTH, k1, dx=DX, dy=DY, kick_x=KICK_X, kick_y=KICK_Y)
            cood = make_coordinate(module)
            arr, _, _ = quad.transfer_array(cood, ds=0.125, endpoint=True)
            single, _, _ = quad.transfer(cood)
            assert_close(np.asarray(arr.s), S0 + np.linspace(0.0, LENGTH, len(arr.s)), err_msg="s grid")
            assert_close(np.asarray(arr.vector)[:, -1], single.vector, err_msg="end point equals single transfer")
            s_rel = np.asarray(arr.s) - S0
            # Analytic check with the element offset included in the map (the offset is applied in the lab frame)
            base = COORD_VECTOR.copy()
            analytic = expected_array(k1, base - np.array([DX, 0.0, DY, 0.0, 0.0, 0.0]), s_rel)
            analytic = analytic + np.array([[DX], [0.0], [DY], [0.0], [0.0], [0.0]])
            assert_close(np.asarray(arr.vector), analytic, err_msg=f"analytic transfer_array k1={k1}")
        except Exception as exc:
            failures.append(f"transfer_array k1={k1} [{module.__name__}]: {type(exc).__name__}: {exc}")
if failures:
    raise AssertionError("\n".join(failures))
print("Case 14 passed: transfer_array with kick and offset, consistent with transfer and the analytic map")


# %% [markdown]
# ## Case 15: dispersion and dispersion_array match finite differences in delta
#
# The additive dispersion is the $\delta$-derivative of the exit vector. The canonical map does not depend on
# $\delta$ (the kick offset is fixed at the reference momentum), so it vanishes. The check is done against
# a central finite difference, with the trivial $\delta \to \delta$ component removed.

# %%
H_DELTA = 1.0e-6
failures = []
for k1 in (K1, -K1, 0.0):
    for module in (pyegret, cppegret):
        try:
            quad = module.Quadrupole("Q", LENGTH, k1, dx=DX, dy=DY, kick_x=KICK_X, kick_y=KICK_Y)
            cood = make_coordinate(module)

            def single_out(delta: float) -> np.ndarray:
                out, _, _ = quad.transfer(make_coordinate(module, delta=delta))
                return np.asarray(out.vector)

            def array_out(delta: float) -> np.ndarray:
                out, _, _ = quad.transfer_array(make_coordinate(module, delta=delta), ds=0.125, endpoint=True)
                return np.asarray(out.vector)

            fd_single = (single_out(DELTA0 + H_DELTA) - single_out(DELTA0 - H_DELTA)) / (2.0 * H_DELTA)
            fd_single[5] = 0.0
            assert_close(fd_single, 0.0, atol=1.0e-7, err_msg=f"map depends on delta k1={k1}")
            assert_close(quad.dispersion(cood, ds=0.125), fd_single, atol=1.0e-7,
                         err_msg=f"dispersion vs finite difference k1={k1}")
            fd_array = (array_out(DELTA0 + H_DELTA) - array_out(DELTA0 - H_DELTA)) / (2.0 * H_DELTA)
            fd_array[5] = 0.0
            disp_array, _ = quad.dispersion_array(cood, ds=0.125, endpoint=True)
            assert_close(np.asarray(disp_array), fd_array, atol=1.0e-7,
                         err_msg=f"dispersion_array vs finite difference k1={k1}")
        except Exception as exc:
            failures.append(f"dispersion k1={k1} [{module.__name__}]: {type(exc).__name__}: {exc}")
if failures:
    raise AssertionError("\n".join(failures))
print("Case 15 passed: dispersion and dispersion_array match finite differences in delta, both backends")


# %% [markdown]
# ## Case 16: trajectories and dispersion of a single quadrupole (ported from egret_test2)
#
# A particle starts at the orbit v0 with momentum delta, and a second particle starts on the dispersion orbit
# v0 + eta0 * delta (eta0 = (eta_x, eta_px, eta_y, eta_py, eta_z, 0)). Their trajectories differ by delta * eta(s),
# so (x - x_delta) / delta = -eta(s) (the "-etax" and "-etay" curves in egret_test2). Without chromaticity,
# eta(s) is the entrance dispersion transported by the transfer matrix. For each parameter set, both backends are checked for:
# (a) the end point of transfer_array equals transfer, (b) the finite-difference dispersion matches the
# dispersion from transfer_array, and (c) Python and C++ agree.
#
# With $h$ the finite-difference step, the dispersion from `transfer_array` is checked against
# $$
# -\eta(s) \approx \frac{z(s;\ z_0,\ \delta = 0) - z(s;\ z_0 + \eta_0 h,\ \delta = h)}{h}
# $$

# %%
DELTA_FD = 1.0e-6
FD_ATOL = 1.0e-8
TRAJ_CASES = [
    dict(name="focusing k1=+2", length=0.5, k1=2.0, init=[1.0e-3, 0.0, 1.0e-3, 0.0, 0.0, 0.0],
         disp=[3.0e-3, 0.0, 3.0e-3, 0.0, 0.0, 0.0], dx=0.0, dy=0.0, kick=(0.0, 0.0)),
    dict(name="defocusing k1=-2", length=0.5, k1=-2.0, init=[1.0e-3, 0.0, 1.0e-3, 0.0, 0.0, 0.0],
         disp=[3.0e-3, 0.0, 3.0e-3, 0.0, 0.0, 0.0], dx=0.0, dy=0.0, kick=(0.0, 0.0)),
    dict(name="long weak k1=+0.5", length=1.0, k1=0.5, init=[0.0, 1.0e-3, 0.0, 1.0e-3, 0.0, 0.0],
         disp=[1.0e-3, -2.0e-4, 5.0e-4, 1.0e-4, 2.0e-4, 0.0], dx=0.0, dy=0.0, kick=(0.0, 0.0)),
    dict(name="offset, kick, k1=-0.7", length=0.8, k1=-0.7, init=[-2.0e-3, 5.0e-4, 1.0e-3, -2.0e-4, 0.0, 0.0],
         disp=[2.0e-3, 1.0e-4, -1.0e-3, 2.0e-4, 0.0, 0.0], dx=1.0e-3, dy=-2.0e-3, kick=(4.0e-4, -3.0e-4)),
    dict(name="zero gradient with kick", length=0.5, k1=0.0, init=[1.0e-3, 0.0, -5.0e-4, 1.0e-4, 0.0, 0.0],
         disp=[2.0e-4, -1.0e-4, 5.0e-5, 1.0e-4, 0.0, 0.0], dx=0.0, dy=0.0, kick=(4.0e-4, -3.0e-4)),
]


def trajectory_arrays(module, case: dict):
    quad = module.Quadrupole("Q", case["length"], case["k1"], dx=case["dx"], dy=case["dy"],
                             kick_x=case["kick"][0], kick_y=case["kick"][1])
    init = np.array(case["init"])
    eta0 = np.array(case["disp"])
    disp0 = module.Dispersion(eta0.copy(), 0.0)
    cood0 = module.Coordinate(init.copy(), 0.0)
    cood_arr, _, disp_arr = quad.transfer_array(cood0, disp0=disp0, ds=0.05, endpoint=True)
    cood_end, _, disp_end = quad.transfer(cood0, disp0=disp0)
    shifted = init + eta0 * DELTA_FD
    shifted[5] = DELTA_FD
    cood_d, _, _ = quad.transfer_array(module.Coordinate(shifted, 0.0), ds=0.05, endpoint=True)
    return cood_arr, disp_arr, cood_end, disp_end, cood_d


def plot_trajectory(case: dict, py_arr, cpp_arr, py_disp, cpp_disp, py_fd: np.ndarray) -> None:
    s = np.asarray(py_arr[0].s)
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(s, np.asarray(py_arr[0].x), "r-", label="x (pyegret)")
    ax.plot(s, np.asarray(cpp_arr[0].x), "ro", markersize=3, label="x (cppegret)")
    ax.plot(s, np.asarray(py_arr[0].y), "b-", label="y (pyegret)")
    ax.plot(s, np.asarray(cpp_arr[0].y), "bo", markersize=3, label="y (cppegret)")
    ax.plot(s, -np.asarray(py_disp.vector)[0], "g--", label="-etax (pyegret)")
    ax.plot(s, -np.asarray(py_disp.vector)[2], "m--", label="-etay (pyegret)")
    ax.plot(s, py_fd[0], "c:", linewidth=3, label="x finite difference")
    ax.set_title(f"Case 16: {case['name']}")
    ax.set_xlabel("s [m]")
    ax.set_ylabel("x, y [m], -eta [m]")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)


failures = []
for case in TRAJ_CASES:
    try:
        py_arr, py_disp, py_end, py_disp_end, py_d = trajectory_arrays(pyegret, case)
        cpp_arr, cpp_disp, cpp_end, cpp_disp_end, cpp_d = trajectory_arrays(cppegret, case)
        for label, arr, disp, end, disp_end, dd in (("python", py_arr, py_disp, py_end, py_disp_end, py_d),
                                                    ("cpp", cpp_arr, cpp_disp, cpp_end, cpp_disp_end, cpp_d)):
            module = pyegret if label == "python" else cppegret
            quad_single_vec = np.asarray(end.vector)
            assert_close(np.asarray(arr.vector)[:, -1], quad_single_vec, atol=1.0e-12,
                         err_msg=f"{label} end point equals transfer")
            assert_close(np.asarray(disp.vector)[:, -1], np.asarray(disp_end.vector), atol=1.0e-12,
                         err_msg=f"{label} dispersion end point equals transfer")
            fd = (np.asarray(arr.vector) - np.asarray(dd.vector)) / DELTA_FD
            assert_close(fd[:5], -np.asarray(disp.vector)[:5], atol=FD_ATOL,
                         err_msg=f"{label} finite-difference dispersion")
        assert_close(np.asarray(cpp_arr.vector), np.asarray(py_arr.vector), atol=1.0e-12,
                     err_msg="python and cpp trajectories agree")
        assert_close(np.asarray(cpp_disp.vector), np.asarray(py_disp.vector), atol=1.0e-12,
                     err_msg="python and cpp dispersion agree")
        py_fd = (np.asarray(py_arr.vector) - np.asarray(py_d.vector)) / DELTA_FD
        plot_trajectory(case, (py_arr,), (cpp_arr,), py_disp, cpp_disp, py_fd)
        plt.show()
    except Exception as exc:
        failures.append(f"{case['name']}: {type(exc).__name__}: {exc}")
if failures:
    raise AssertionError("\n".join(failures))
print(f"Case 16 passed: {len(TRAJ_CASES)} trajectory and dispersion parameter sets, both backends")


# %% [markdown]
# ## Case 17: alignment offsets (dx, dy) and longitudinal offset (ds) in both backends
#
# An element with offsets is a drift of `ds`, then the centred map applied to the coordinate relative to the offset,
# then the offset restored, then a drift of `-ds`. The exit coordinate and the envelope (beta, alpha, emittance) are
# checked against this map. The orbit error is the exit offset of a particle that enters on the axis.
#
# With $D(\ell) = \begin{pmatrix} 1 & \ell \\ 0 & 1 \end{pmatrix}$ acting on $(x, p_x)$ and $(y, p_y)$, the aligned element is a drift of $\Delta s$, the offset map, and a drift of $-\Delta s$:
# $$
# z_{\mathrm{out}} = D(-\Delta s)\,\bigl[M\,(D(\Delta s)\,z_{\mathrm{in}} - o) + o\bigr], \qquad
# \Sigma_{\mathrm{out}} = T\,\Sigma_{\mathrm{in}}\,T^{\mathsf{T}}, \qquad T = D(-\Delta s)\,M\,D(\Delta s)
# $$
# The covariance is independent of $o$, since the offset only affects the affine part of the map.

# %%
ALIGN_CASES = [(1.0e-3, 0.0, 0.0), (0.0, -2.0e-3, 0.0), (0.0, 0.0, 3.0e-2), (1.5e-3, -8.0e-4, -2.0e-2)]  # (dx, dy, ds) in metres
ALIGN_DS_TRANSFER = 0.1


def drift(length: float) -> np.ndarray:
    tmat = np.eye(STATE_DIM)
    tmat[0, 1] = length
    tmat[2, 3] = length
    return tmat


def expected_aligned(centred_matrix: np.ndarray, vector: np.ndarray, dx: float, dy: float, ds: float) -> np.ndarray:
    offset = np.array([dx, 0.0, dy, 0.0, 0.0, 0.0])
    return drift(-ds) @ (centred_matrix @ (drift(ds) @ vector - offset) + offset)


for dx, dy, ds in ALIGN_CASES:
    centred = quad_matrix(LENGTH, K1)
    expected = expected_aligned(centred, COORD_VECTOR, dx, dy, ds)
    tmat_expected = (drift(-ds) @ centred @ drift(ds))[:4, :4]  # Envelope receives the 4x4 block
    for module in (pyegret, cppegret):
        quad = make_quad(module, dx=dx, dy=dy, ds=ds)
        cood, evlp, _ = quad.transfer(make_coordinate(module), module.Envelope(cov=COV.copy(), s=S0), None, ALIGN_DS_TRANSFER)
        assert_close(cood.vector, expected, err_msg=f"{module.__name__} dx={dx} dy={dy} ds={ds} coordinate")
        assert_close(evlp.cov, tmat_expected @ COV @ tmat_expected.T, atol=1.0e-9,
                     err_msg=f"{module.__name__} ds={ds} envelope")
        axis_out, _, _ = quad.transfer(make_coordinate(module, vector=np.zeros(STATE_DIM)), None, None,
                                       ALIGN_DS_TRANSFER)
        orbit_error = float(np.max(np.abs(axis_out.vector)))
        print(f"{module.__name__:14s} dx={dx:+.1e} dy={dy:+.1e} ds={ds:+.1e}: "
              f"exit orbit error {orbit_error:.3e} m, sigma_x^2 {evlp.cov[0, 0]:.6f} "
              f"(check {(tmat_expected @ COV @ tmat_expected.T)[0, 0]:.6f})")
print("Case 17 passed: aligned quadrupole coordinate, envelope, and on-axis orbit error, in both backends")


# %% [markdown]
# ## Case 18: additive dispersion vanishes at nonzero delta (no chromaticity)
#
# The dispersion is $\partial z_{\mathrm{out}}/\partial\delta$ of the map. Since the map does not depend on $\delta$,
# it is zero at every $\delta$. It is checked against a central difference in $\delta$ at $\delta = 0.2$ and
# $-0.3$ (the trivial $\delta \to \delta$ component removed), and the two backends are compared.

# %%
for delta in (0.2, -0.3):
    for k1 in (K1, -K1):
        py_quad = make_quad(pyegret, k1)
        plus = py_quad.transfer(make_coordinate(pyegret, delta=delta + H_DELTA))[0].vector
        minus = py_quad.transfer(make_coordinate(pyegret, delta=delta - H_DELTA))[0].vector
        expected = (np.asarray(plus) - np.asarray(minus)) / (2.0 * H_DELTA)
        expected[5] = 0.0
        py_disp = py_quad.dispersion(make_coordinate(pyegret, delta=delta), ds=0.125)
        cpp_disp = make_quad(cppegret, k1).dispersion(make_coordinate(cppegret, delta=delta), ds=0.125)
        assert_close(expected, 0.0, atol=1.0e-9, err_msg=f"map depends on delta={delta} k1={k1}")
        assert_close(py_disp, expected, atol=1.0e-9, err_msg=f"py dispersion delta={delta} k1={k1}")
        assert_close(cpp_disp, expected, atol=1.0e-9, err_msg=f"cpp dispersion delta={delta} k1={k1}")
        print(f"delta={delta:+.1f} k1={k1:+.1f}: eta_x = {float(py_disp[0]):.6e} m (pyegret), "
              f"{float(cpp_disp[0]):.6e} m (cppegret)")
print("Case 18 passed: additive dispersion is zero at nonzero delta, both backends")


# %% [markdown]
# ## Summary

# %%
print("Quadrupole parity cases finished.")
