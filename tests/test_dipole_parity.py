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
# tests/test_dipole_parity.py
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
# # Dipole parity test (`pyegret` vs `cppegret`)
#
# This notebook verifies `Dipole` behavior parity between:
# - `egret.python.Dipole` (pure-Python reference)
# - `egret.cpp.Dipole` (C++ backend wrapper)
#
# Coordinates, dispersions, and transfer matrices are canonical 6D objects `[x, px, y, py, z, delta]` (6x6 matrices).
# The Hamiltonian is strict second order, so the optics does not depend on `delta` and equals the sector-bend map
# with `rho = L / theta`; the only longitudinal coupling is `dz/ds = -h x` (`R56 = -(L - rho sin(theta))`).
# The transverse 4x4 block of each matrix is checked against the analytic sector-bend map.
# Edge angles and pole-face curvatures are not applied by either backend and are not tested here.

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
LENGTH = 1.0
ANGLE = 0.1
K1_COMBINED = 0.3
ATOL = 1.0e-12
METHODS = ("midpoint", "rk4", "symplectic1", "symplectic2", "symplectic4")
Z0 = -0.02
DELTA0 = 3.0e-4
COORD_VECTOR = np.array([1.0e-3, 2.0e-4, -5.0e-4, 1.0e-4, Z0, DELTA0])  # x, px, y, py, z, delta
S0 = 0.25
DISP_VECTOR = np.array([2.0e-4, -1.0e-4, 5.0e-5, 1.0e-4, 0.0, 0.0])  # eta_x, eta_px, eta_y, eta_py, eta_z, eta_delta
STATE_DIM = 6
TRANSVERSE_DIM = 4


def sector_matrix(length: float, angle: float) -> np.ndarray:
    # Transverse 4x4 block of a sector bend without quadrupole component: x-plane sector map, y-plane drift.
    # The strict second-order optics does not depend on delta.
    rho = length / angle
    phi = angle
    tmat = np.eye(4)
    tmat[0:2, 0:2] = np.array([[np.cos(phi), rho * np.sin(phi)], [-np.sin(phi) / rho, np.cos(phi)]])
    tmat[2, 3] = length
    return tmat


def partial_sector_matrix(s_val: float, length: float, angle: float) -> np.ndarray:
    # Map from the entrance to s_val inside the bend: radius rho = length / angle is fixed, arc angle phi = s_val / rho.
    rho = length / angle
    phi = s_val / rho
    tmat = np.eye(4)
    tmat[0:2, 0:2] = np.array([[np.cos(phi), rho * np.sin(phi)], [-np.sin(phi) / rho, np.cos(phi)]])
    tmat[2, 3] = s_val
    return tmat


def sector_dispersion(length: float, angle: float) -> np.ndarray:
    rho = length / angle
    return np.array([rho * (1.0 - np.cos(angle)), np.sin(angle), 0.0, 0.0])


def sector_r56(length: float, angle: float) -> float:
    # R56 of a sector bend with the z' = -h x convention.
    rho = length / angle
    return -(length - rho * np.sin(angle))


def tr(tmat) -> np.ndarray:
    # Transverse 4x4 block of a 6x6 transfer matrix.
    return np.asarray(tmat)[..., :TRANSVERSE_DIM, :TRANSVERSE_DIM]


def make_dipole(module, **kwargs):
    return module.Dipole("B", LENGTH, ANGLE, **kwargs)


def make_coordinate(module, vector: np.ndarray = COORD_VECTOR, delta: float = DELTA0):
    vec = vector.copy()
    vec[5] = delta
    return module.Coordinate(vec, S0)


def assert_close(left, right, atol: float = ATOL, err_msg: str = "") -> None:
    np.testing.assert_allclose(np.asarray(left, dtype=float), np.asarray(right, dtype=float),
                               atol=atol, rtol=0.0, err_msg=err_msg)


def assert_raises(fn, expected: type[Exception]) -> None:
    try:
        fn()
    except expected:
        return
    except Exception as exc:
        raise AssertionError(f"expected {expected.__name__}, got {type(exc).__name__}: {exc}") from exc
    raise AssertionError(f"expected {expected.__name__} but none was raised")


def plot_profile_parity(x_values: np.ndarray, py_values: np.ndarray, cpp_values: np.ndarray, title: str) -> None:
    fig, ax = plt.subplots(figsize=(7.0, 4.0))
    ax.plot(x_values, py_values, "o-", label="pyegret")
    ax.plot(x_values, cpp_values, "x--", label="cppegret")
    ax.set_title(title)
    ax.set_xlabel("k1 [1/m^2]")
    ax.set_ylabel("R12 [m]")
    ax.legend()
    ax.grid(alpha=0.3)


# %% [markdown]
# ## Case 1: constructor parity, attributes, `rho`, and `copy()`

# %%
py_dip = pyegret.Dipole("B", LENGTH, ANGLE, k1=K1_COMBINED, dx=1.0e-3, dy=-2.0e-3, ds=0.1, tilt=0.2, info="bend")
cpp_dip = cppegret.Dipole("B", LENGTH, ANGLE, k1=K1_COMBINED, dx=1.0e-3, dy=-2.0e-3, ds=0.1, tilt=0.2, info="bend")

for name, expected in {"length": LENGTH, "angle": ANGLE, "k1": K1_COMBINED, "dx": 1.0e-3,
                       "dy": -2.0e-3, "ds": 0.1, "tilt": 0.2}.items():
    assert_close(getattr(py_dip, name), expected, err_msg=f"py {name}")
    assert_close(getattr(cpp_dip, name), expected, err_msg=f"cpp {name}")
assert_close(py_dip.rho, LENGTH / ANGLE, err_msg="py rho")
assert_close(cpp_dip.rho, LENGTH / ANGLE, err_msg="cpp rho")
assert py_dip.info == cpp_dip.info == "bend"

py_copy = py_dip.copy()
cpp_copy = cpp_dip.copy()
assert_close(py_copy.rho, LENGTH / ANGLE, err_msg="py copy rho")
assert_close(cpp_copy.rho, LENGTH / ANGLE, err_msg="cpp copy rho")
assert_close(py_copy.k1, K1_COMBINED)
assert_close(cpp_copy.k1, K1_COMBINED)
print("Case 1 passed: constructor parity, attributes, rho, and copy")


# %% [markdown]
# ## Case 2: sector-bend transfer matrix parity and analytic form (k1 = 0); the optics does not depend on delta

# %%
for delta in (0.0, 1.0e-3, -2.0e-3):
    coord = make_coordinate(pyegret, delta=delta)
    py_tmat = make_dipole(pyegret).transfer_matrix(coord)
    cpp_tmat = make_dipole(cppegret).transfer_matrix(make_coordinate(cppegret, delta=delta))
    assert np.asarray(py_tmat).shape == np.asarray(cpp_tmat).shape == (STATE_DIM, STATE_DIM)
    assert_close(tr(py_tmat), sector_matrix(LENGTH, ANGLE), err_msg=f"py analytic delta={delta}")
    assert_close(tr(cpp_tmat), sector_matrix(LENGTH, ANGLE), err_msg=f"cpp analytic delta={delta}")
    assert_close(cpp_tmat, py_tmat, err_msg=f"parity delta={delta}")

for module in (pyegret, cppegret):
    for method in METHODS:
        tmat = with_method(make_dipole(module), method).transfer_matrix(make_coordinate(module, delta=0.0), 0.1)
        assert_close(tr(tmat), sector_matrix(LENGTH, ANGLE), err_msg=f"{module.__name__} method={method}")
print("Case 2 passed: sector-bend transfer matrix parity, analytic form, and delta independence")


# %% [markdown]
# ## Case 3: combined-function transfer matrix parity; the k1 -> 0 limit reduces to the sector bend

# %%
K1_VALUES = np.linspace(-0.4, 0.4, 9)
py_r12 = np.array([make_dipole(pyegret, k1=k1).transfer_matrix()[0, 1] for k1 in K1_VALUES])
cpp_r12 = np.array([make_dipole(cppegret, k1=k1).transfer_matrix()[0, 1] for k1 in K1_VALUES])
assert_close(cpp_r12, py_r12, err_msg="R12 over k1 range")

for module in (pyegret, cppegret):
    tiny = make_dipole(module, k1=1.0e-9).transfer_matrix()
    assert_close(tr(tiny), sector_matrix(LENGTH, ANGLE), atol=1.0e-7, err_msg=f"{module.__name__} k1 -> 0")

plot_profile_parity(K1_VALUES, py_r12, cpp_r12, "Case 3 R12 parity over k1")
print("Case 3 passed: combined-function parity and k1 -> 0 limit")


# %% [markdown]
# ## Case 4: dispersion parity and the analytic sector-bend dispersion

# %%
expected_disp = sector_dispersion(LENGTH, ANGLE)
py_disp = make_dipole(pyegret).dispersion(make_coordinate(pyegret, vector=np.zeros(STATE_DIM), delta=0.0))
cpp_disp = make_dipole(cppegret).dispersion(make_coordinate(cppegret, vector=np.zeros(STATE_DIM), delta=0.0))
expected_r56 = sector_r56(LENGTH, ANGLE)
for label, disp in (("py", py_disp), ("cpp", cpp_disp)):
    assert_close(disp[:TRANSVERSE_DIM], expected_disp, err_msg=f"{label} dispersion analytic")
    assert_close(disp[4], expected_r56, err_msg=f"{label} eta_z = R56")
    assert_close(disp[5], 0.0, err_msg=f"{label} eta_delta")
assert_close(cpp_disp, py_disp, err_msg="parity dispersion")
# The dispersion also depends on the coordinate vector; both backends must agree for a non-zero orbit.
py_disp_v = make_dipole(pyegret).dispersion(make_coordinate(pyegret, delta=0.0))
cpp_disp_v = make_dipole(cppegret).dispersion(make_coordinate(cppegret, delta=0.0))
assert_close(cpp_disp_v, py_disp_v, err_msg="parity dispersion with non-zero orbit")
print("Case 4 passed: dispersion parity and analytic sector-bend dispersion")


# %% [markdown]
# ## Case 5: coordinate transfer parity and offset behavior

# %%
expected_vector = sector_matrix(LENGTH, ANGLE) @ COORD_VECTOR[:TRANSVERSE_DIM]
py_out, _, _ = make_dipole(pyegret).transfer(make_coordinate(pyegret, delta=0.0))
cpp_out, _, _ = make_dipole(cppegret).transfer(make_coordinate(cppegret, delta=0.0))
assert_close(py_out.vector[:TRANSVERSE_DIM], expected_vector, err_msg="py coordinate analytic")
assert_close(cpp_out.vector[:TRANSVERSE_DIM], expected_vector, err_msg="cpp coordinate analytic")
assert_close(cpp_out.vector, py_out.vector, err_msg="parity coordinate")
assert_close(cpp_out.s, S0 + LENGTH)

# Momentum offset: the map does not depend on delta, but the dipole bends the off-momentum particle (px kick h delta)
py_off, _, _ = make_dipole(pyegret).transfer(make_coordinate(pyegret, delta=DELTA0))
cpp_off, _, _ = make_dipole(cppegret).transfer(make_coordinate(cppegret, delta=DELTA0))
assert_close(cpp_off.vector, py_off.vector, err_msg="parity with momentum offset")

# Element offsets: parity between backends
py_shift, _, _ = make_dipole(pyegret, dx=1.0e-3, dy=-2.0e-3).transfer(make_coordinate(pyegret, delta=0.0))
cpp_shift, _, _ = make_dipole(cppegret, dx=1.0e-3, dy=-2.0e-3).transfer(make_coordinate(cppegret, delta=0.0))
assert_close(cpp_shift.vector, py_shift.vector, err_msg="parity with element offsets")
assert_close(py_out.delta, 0.0, err_msg="delta passes through")
print("Case 5 passed: coordinate transfer parity, momentum offset, and element offsets")


# %% [markdown]
# ## Case 6: envelope and dispersion transfer parity

# %%
COV = np.zeros((4, 4))
COV[0:2, 0:2] = np.array([[5.0, -0.3], [-0.3, 1.09 / 5.0]])
COV[2:4, 2:4] = np.array([[3.0, 0.1], [0.1, 1.01 / 3.0]])
tmat0 = sector_matrix(LENGTH, ANGLE)
expected_cov = tmat0 @ COV @ tmat0.T

py_env = pyegret.Envelope(cov=COV.copy(), s=S0)
cpp_env = cppegret.Envelope(cov=COV.copy(), s=S0)
_, py_env_out, _ = make_dipole(pyegret).transfer(make_coordinate(pyegret, delta=0.0), py_env)
_, cpp_env_out, _ = make_dipole(cppegret).transfer(make_coordinate(cppegret, delta=0.0), cpp_env)
assert_close(py_env_out.cov, expected_cov, atol=1.0e-10, err_msg="py envelope analytic")
assert_close(cpp_env_out.cov, expected_cov, atol=1.0e-10, err_msg="cpp envelope analytic")
assert_close(cpp_env_out.cov, py_env_out.cov, atol=1.0e-10, err_msg="parity envelope")

py_disp_in = pyegret.Dispersion(DISP_VECTOR.copy(), S0)
cpp_disp_in = cppegret.Dispersion(DISP_VECTOR.copy(), S0)
_, _, py_disp_out = make_dipole(pyegret).transfer(make_coordinate(pyegret, delta=0.0), None, py_disp_in)
_, _, cpp_disp_out = make_dipole(cppegret).transfer(make_coordinate(cppegret, delta=0.0), None, cpp_disp_in)
assert_close(cpp_disp_out.vector, py_disp_out.vector, err_msg="parity dispersion transfer")
print("Case 6 passed: envelope and dispersion transfer parity")


# %% [markdown]
# ## Case 7: transfer matrix array and coordinate array parity (N-first layout)

# %%
py_arr, py_s = make_dipole(pyegret).transfer_matrix_array(ds=0.25, endpoint=True)
cpp_arr, cpp_s = make_dipole(cppegret).transfer_matrix_array(ds=0.25, endpoint=True)
assert np.asarray(py_arr).shape == np.asarray(cpp_arr).shape == (len(py_s), STATE_DIM, STATE_DIM)
assert_close(py_s, cpp_s, err_msg="array s")
assert_close(py_arr, cpp_arr, err_msg="tmat array parity")
for k, s_val in enumerate(py_s):
    assert_close(tr(np.asarray(py_arr)[k]), partial_sector_matrix(s_val, LENGTH, ANGLE), err_msg=f"analytic at s={s_val}")

py_carr, _, _ = make_dipole(pyegret).transfer_array(make_coordinate(pyegret, delta=0.0), ds=0.25, endpoint=True)
cpp_carr, _, _ = make_dipole(cppegret).transfer_array(make_coordinate(cppegret, delta=0.0), ds=0.25, endpoint=True)
assert_close(py_carr.s, cpp_carr.s, err_msg="coordinate array s")
assert_close(py_carr.vector, cpp_carr.vector, err_msg="coordinate array vector")
print("Case 7 passed: transfer matrix array and coordinate array parity")


# %% [markdown]
# ## Case 8: zero bending angle is rejected with `ValueError` in both backends

# %%
assert_raises(lambda: pyegret.Dipole("B", LENGTH, 0.0), ValueError)
assert_raises(lambda: cppegret.Dipole("B", LENGTH, 0.0), ValueError)
print("Case 8 passed: zero bending angle rejected in both backends")


# %% [markdown]
# ## Case 9: changing `length` updates `rho` and the transfer matrix in both backends

# %%
NEW_LENGTH = 2.0
py_set = make_dipole(pyegret)
cpp_set = make_dipole(cppegret)
py_set.length = NEW_LENGTH
cpp_set.length = NEW_LENGTH

assert_close(py_set.rho, NEW_LENGTH / ANGLE, err_msg="py rho after length setter")
assert_close(cpp_set.rho, NEW_LENGTH / ANGLE, err_msg="cpp rho after length setter")
assert_close(tr(py_set.transfer_matrix()), sector_matrix(NEW_LENGTH, ANGLE), err_msg="py tmat after length setter")
assert_close(tr(cpp_set.transfer_matrix()), sector_matrix(NEW_LENGTH, ANGLE), err_msg="cpp tmat after length setter")
print("Case 9 passed: length setter updates rho and the transfer matrix")


# %% [markdown]
# ## Case 10: changing `angle` updates `rho` and the transfer matrix in both backends

# %%
NEW_ANGLE = 0.05
py_ang = make_dipole(pyegret)
py_ang.angle = NEW_ANGLE
assert_close(py_ang.rho, LENGTH / NEW_ANGLE, err_msg="py rho after angle setter")
assert_close(tr(py_ang.transfer_matrix()), sector_matrix(LENGTH, NEW_ANGLE), err_msg="py tmat after angle setter")

cpp_ang = make_dipole(cppegret)
cpp_ang.angle = NEW_ANGLE
assert_close(cpp_ang.rho, LENGTH / NEW_ANGLE, err_msg="cpp rho after angle setter")
assert_close(tr(cpp_ang.transfer_matrix()), sector_matrix(LENGTH, NEW_ANGLE), err_msg="cpp tmat after angle setter")

# Setting the angle to zero is rejected, as in the constructor
assert_raises(lambda: setattr(make_dipole(pyegret), "angle", 0.0), ValueError)
assert_raises(lambda: setattr(make_dipole(cppegret), "angle", 0.0), ValueError)
print("Case 10 passed: angle setter updates rho and the transfer matrix; zero angle rejected")


# %% [markdown]
# ## Case 11: trajectories and dispersion of a single bend (same checks as the quadrupole trajectory case)
#
# A particle starts at the orbit v0 with momentum delta, and a second particle starts at v0 + eta0 * delta.
# Their trajectories differ by delta * eta(s), so (x_delta - x) / delta = eta(s) (canonical dispersion, 6D).
# For each parameter set, both backends are checked for:
# (a) the end point of transfer_array equals transfer (coordinates and dispersion),
# (b) the finite-difference dispersion matches the dispersion from transfer_array,
# (c) Python and C++ agree.

# %%
DELTA_FD = 1.0e-6
FD_ATOL = 1.0e-8
BEND_TRAJ_CASES = [
    dict(name="sector bend, no quadrupole", length=1.0, angle=0.1, k1=0.0, init=[1.0e-3, 0.0, 1.0e-3, 0.0, 0.0, 0.0],
         disp=[3.0e-3, 0.0, 3.0e-3, 0.0, 0.0, 0.0], dx=0.0, dy=0.0),
    dict(name="combined function, k1=+0.5", length=0.5, angle=0.2, k1=0.5, init=[-2.0e-3, 5.0e-4, 1.0e-3, -2.0e-4, 0.0, 0.0],
         disp=[2.0e-3, 1.0e-4, -1.0e-3, 2.0e-4, 0.0, 0.0], dx=0.0, dy=0.0),
    dict(name="offset, combined function, k1=-0.3", length=1.2, angle=0.05, k1=-0.3,
         init=[1.0e-3, 0.0, -1.0e-3, 1.0e-4, 0.0, 0.0], disp=[1.0e-3, -2.0e-4, 5.0e-4, 1.0e-4, 0.0, 0.0], dx=1.0e-3, dy=-2.0e-3),
]


def bend_trajectory_arrays(module, case: dict):
    bend = module.Dipole("B", case["length"], case["angle"], k1=case["k1"], dx=case["dx"], dy=case["dy"])
    init = np.array(case["init"])
    eta0 = np.array(case["disp"])
    disp0 = module.Dispersion(eta0.copy(), 0.0)
    cood0 = module.Coordinate(init.copy(), 0.0)
    shift = eta0.copy()
    shift[5] = 1.0
    cood_arr, _, disp_arr = bend.transfer_array(cood0, disp0=disp0, ds=0.05, endpoint=True)
    cood_end, _, disp_end = bend.transfer(cood0, disp0=disp0)
    cood_plus, _, _ = bend.transfer_array(module.Coordinate(init + shift * DELTA_FD, 0.0), ds=0.05, endpoint=True)
    cood_minus, _, _ = bend.transfer_array(module.Coordinate(init - shift * DELTA_FD, 0.0), ds=0.05, endpoint=True)
    # Central difference in delta: (x_plus - x_minus) / (2 delta) = eta(s) with O(delta^2) truncation error
    fd = (np.asarray(cood_plus.vector) - np.asarray(cood_minus.vector)) / (2.0 * DELTA_FD)
    return cood_arr, disp_arr, cood_end, disp_end, fd


def plot_bend_trajectory(case: dict, py_arr, cpp_arr, py_disp, py_fd: np.ndarray) -> None:
    s = np.asarray(py_arr.s)
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(s, np.asarray(py_arr.x), "r-", label="x (pyegret)")
    ax.plot(s, np.asarray(cpp_arr.x), "ro", markersize=3, label="x (cppegret)")
    ax.plot(s, np.asarray(py_arr.y), "b-", label="y (pyegret)")
    ax.plot(s, np.asarray(cpp_arr.y), "bo", markersize=3, label="y (cppegret)")
    ax.plot(s, np.asarray(py_disp.vector)[0], "g--", label="etax (pyegret)")
    ax.plot(s, np.asarray(py_disp.vector)[2], "m--", label="etay (pyegret)")
    ax.plot(s, py_fd[0], "c:", linewidth=3, label="x finite difference")
    ax.set_title(f"Case 11: {case['name']}")
    ax.set_xlabel("s [m]")
    ax.set_ylabel("x, y [m], eta [m]")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)


failures = []
for case in BEND_TRAJ_CASES:
    try:
        results = {}
        for module in (pyegret, cppegret):
            results[module.__name__] = bend_trajectory_arrays(module, case)
        py_arr, py_disp, py_end, py_disp_end, py_fd = results["egret.python"]
        cpp_arr, cpp_disp, cpp_end, cpp_disp_end, cpp_fd = results["egret.cpp"]
        for label, arr, disp, end, disp_end, fd in (("python", py_arr, py_disp, py_end, py_disp_end, py_fd),
                                                    ("cpp", cpp_arr, cpp_disp, cpp_end, cpp_disp_end, cpp_fd)):
            try:
                assert_close(np.asarray(arr.vector)[:, -1], np.asarray(end.vector), atol=1.0e-12,
                             err_msg=f"{label} end point equals transfer")
            except AssertionError as exc:
                failures.append(f"{case['name']} [{label}] end point: {exc}")
            try:
                assert_close(np.asarray(disp.vector)[:, -1], np.asarray(disp_end.vector), atol=1.0e-12,
                             err_msg=f"{label} dispersion end point equals transfer")
            except AssertionError as exc:
                failures.append(f"{case['name']} [{label}] dispersion end point: {exc}")
            try:
                assert_close(fd[:5], np.asarray(disp.vector)[:5], atol=FD_ATOL, err_msg=f"{label} finite-difference dispersion")
            except AssertionError as exc:
                failures.append(f"{case['name']} [{label}] finite-difference dispersion: {exc}")
        assert_close(np.asarray(cpp_arr.vector), np.asarray(py_arr.vector), atol=1.0e-12,
                     err_msg="python and cpp trajectories agree")
        assert_close(np.asarray(cpp_disp.vector), np.asarray(py_disp.vector), atol=1.0e-12,
                     err_msg="python and cpp dispersion agree")
        plot_bend_trajectory(case, py_arr, cpp_arr, py_disp, py_fd)
        plt.show()
    except Exception as exc:
        failures.append(f"{case['name']}: {type(exc).__name__}: {exc}")
if failures:
    raise AssertionError("\n".join(failures))
print(f"Case 11 passed: {len(BEND_TRAJ_CASES)} bend trajectory and dispersion parameter sets, both backends")


# %% [markdown]
# ## Case 12: transfer from a point inside a dipole with element offsets, envelope, dispersion, and arrays
#
# The dipole is offset in x, y, and s. The transfer from `s0` inside the magnet is checked for the matrix,
# the coordinate, the envelope, the dispersion, and the transfer arrays.

# %%
ALIGN_LENGTH = 1.2
ALIGN_ANGLE = 0.25
ALIGN_S0 = 0.35
ALIGN_DS = 0.05
ALIGN_OFFSET = dict(dx=1.5e-3, dy=-8.0e-4, ds=2.0e-3)
ALIGN_VECTOR = np.array([1.0e-3, -2.0e-4, 3.0e-4, 4.0e-4, -0.1, 0.01])
ALIGN_DISP = np.array([2.0e-4, -1.0e-4, 5.0e-5, 1.0e-4, 0.0, 0.0])


def aligned_case(module):
    element = module.Dipole("D", ALIGN_LENGTH, ALIGN_ANGLE, **ALIGN_OFFSET)
    cood0 = module.Coordinate(ALIGN_VECTOR.copy(), 0.2)
    evlp0 = module.Envelope()
    disp0 = module.Dispersion(ALIGN_DISP.copy(), 0.2)
    return element, cood0, evlp0, disp0


py_elem, py_cood0, py_evlp0, py_disp0 = aligned_case(pyegret)
cpp_elem, cpp_cood0, cpp_evlp0, cpp_disp0 = aligned_case(cppegret)

assert_close(cpp_elem.transfer_matrix_from_s(ALIGN_S0, cpp_cood0, ALIGN_DS),
             py_elem.transfer_matrix_from_s(ALIGN_S0, py_cood0, ALIGN_DS), atol=1.0e-12, err_msg="aligned matrix from s")

py_cood, py_evlp, py_disp = py_elem.transfer_from_s(ALIGN_S0, py_cood0, py_evlp0, py_disp0, ds=ALIGN_DS)
cpp_cood, cpp_evlp, cpp_disp = cpp_elem.transfer_from_s(ALIGN_S0, cpp_cood0, cpp_evlp0, cpp_disp0, ds=ALIGN_DS)
assert_close(cpp_cood.vector, py_cood.vector, atol=1.0e-12, err_msg="aligned coordinate from s")
assert_close([cpp_cood.s, cpp_cood.z, cpp_cood.delta], [py_cood.s, py_cood.z, py_cood.delta], atol=1.0e-12,
             err_msg="aligned coordinate s, z, delta")
assert_close(cpp_evlp.cov, py_evlp.cov, atol=1.0e-12, err_msg="aligned envelope from s")
assert_close(cpp_evlp.s, py_evlp.s, atol=1.0e-12, err_msg="aligned envelope s")
assert_close(cpp_disp.vector, py_disp.vector, atol=1.0e-12, err_msg="aligned dispersion from s")
assert_close(cpp_disp.s, py_disp.s, atol=1.0e-12, err_msg="aligned dispersion s")

py_arr, py_arr_evlp, py_arr_disp = py_elem.transfer_array_from_s(ALIGN_S0, py_cood0, py_evlp0, py_disp0,
                                                                 ds=ALIGN_DS, endpoint=True)
cpp_arr, cpp_arr_evlp, cpp_arr_disp = cpp_elem.transfer_array_from_s(ALIGN_S0, cpp_cood0, cpp_evlp0, cpp_disp0,
                                                                     ds=ALIGN_DS, endpoint=True)
assert_close(cpp_arr.vector, py_arr.vector, atol=1.0e-12, err_msg="aligned coordinate array")
assert_close(cpp_arr.s, py_arr.s, atol=1.0e-12, err_msg="aligned coordinate array s")
assert_close(cpp_arr_evlp.cov[0], py_arr_evlp.cov[0], atol=1.0e-12, err_msg="aligned envelope array")
assert_close(cpp_arr_disp.vector, py_arr_disp.vector, atol=1.0e-12, err_msg="aligned dispersion array")
assert_close(cpp_arr_disp.s, py_arr_disp.s, atol=1.0e-12, err_msg="aligned dispersion array s")
print("Case 12 passed: aligned dipole transfer from s, with envelope, dispersion, and arrays, in both backends")


# %% [markdown]
# ## Case 13: alignment offsets (dx, dy) and longitudinal offset (ds) in both backends
#
# An element with offsets is a drift of `ds`, then the centred map applied to the coordinate relative to the offset,
# then the offset restored, then a drift of `-ds`. The exit coordinate and the envelope (beta, alpha, emittance) are
# checked against this map. The orbit error is the exit offset of a particle that enters on the axis.

# %%
ALIGN_CASES = [(1.0e-3, 0.0, 0.0), (0.0, -2.0e-3, 0.0), (0.0, 0.0, 3.0e-2), (1.5e-3, -8.0e-4, -2.0e-2)]  # (dx, dy, ds) in metres
ALIGN_DS_TRANSFER = 0.1
ALIGN_COV = np.zeros((4, 4))
ALIGN_COV[0:2, 0:2] = np.array([[5.0, -0.3], [-0.3, 1.09 / 5.0]])
ALIGN_COV[2:4, 2:4] = np.array([[3.0, 0.1], [0.1, 1.01 / 3.0]])


def drift(length: float) -> np.ndarray:
    # Transverse 4x4 drift; z and delta pass through a drift unchanged.
    tmat = np.eye(TRANSVERSE_DIM)
    tmat[0, 1] = length
    tmat[2, 3] = length
    return tmat


def expected_aligned(centred_matrix: np.ndarray, vector: np.ndarray, dx: float, dy: float, ds: float) -> np.ndarray:
    # Transverse part of the aligned map; the centred matrix is the 4x4 sector-bend block.
    offset = np.array([dx, 0.0, dy, 0.0])
    return drift(-ds) @ (centred_matrix @ (drift(ds) @ vector[:TRANSVERSE_DIM] - offset) + offset)


for dx, dy, ds in ALIGN_CASES:
    centred = sector_matrix(LENGTH, ANGLE)
    expected = expected_aligned(centred, COORD_VECTOR, dx, dy, ds)
    tmat_expected = drift(-ds) @ centred @ drift(ds)
    for module in (pyegret, cppegret):
        bend = module.Dipole("B", LENGTH, ANGLE, dx=dx, dy=dy, ds=ds)
        cood, evlp, _ = bend.transfer(module.Coordinate(COORD_VECTOR * np.array([1.0, 1.0, 1.0, 1.0, 1.0, 0.0]), S0),
                                      module.Envelope(cov=ALIGN_COV.copy(), s=S0), None, ALIGN_DS_TRANSFER)
        assert_close(cood.vector[:TRANSVERSE_DIM], expected, err_msg=f"{module.__name__} dx={dx} dy={dy} ds={ds} coordinate")
        assert_close(cood.delta, 0.0, err_msg=f"{module.__name__} delta passes through")
        assert_close(evlp.cov, tmat_expected @ ALIGN_COV @ tmat_expected.T, atol=1.0e-10,
                     err_msg=f"{module.__name__} ds={ds} envelope")
        axis_out, _, _ = bend.transfer(module.Coordinate(np.zeros(STATE_DIM), S0), None, None, ALIGN_DS_TRANSFER)
        orbit_error = float(np.max(np.abs(axis_out.vector[:TRANSVERSE_DIM])))
        sigma_x2 = float((evlp.cov[0, 0]))
        sigma_x2_centred = float((tmat_expected @ ALIGN_COV @ tmat_expected.T)[0, 0])
        print(f"{module.__name__:14s} dx={dx:+.1e} dy={dy:+.1e} ds={ds:+.1e}: "
              f"exit orbit error {orbit_error:.3e} m, sigma_x^2 {sigma_x2:.6f} (check {sigma_x2_centred:.6f})")
print("Case 13 passed: aligned bend coordinate, envelope, and on-axis orbit error, in both backends")


# %% [markdown]
# ## Summary

# %%
print("Dipole parity cases finished.")
