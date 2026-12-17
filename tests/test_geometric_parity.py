# ---
# jupyter:
#   jupytext:
#     cell_metadata_filter: -all
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.5
#   kernelspec:
#     display_name: egret
#     language: python
#     name: python3
# ---

# %% [markdown]
# tests/test_geometric_parity.py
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
# # Geometric tracking parity test (`pyegret` vs `cppegret`)
#
# This notebook verifies the `geometric` tracking method (the v0.3.3 maps in `(x, x', y, y')`, `x' = px / (1 + delta)`)
# between `egret.python` and `egret.cpp` for every element type and integration method, and shows how far the
# geometric maps are from the strict second-order (`canonical2`) maps as `delta` grows. At `delta = 0` the transverse
# maps of both methods coincide (the longitudinal `z` is not changed by `geometric`). Synthetic fixtures only.

# %%
from __future__ import annotations

import sys

import matplotlib

# Plain `python` runs must not open plot windows; Jupyter (IPython loaded) keeps its inline backend.
if "IPython" not in sys.modules:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

import egret.cpp as _cppegret
import egret.python as _pyegret
from _ci_helpers import GEOMETRIC, tracking_backend
from _geometric_cases import CASE_BUILDERS, INPUT_GEOMETRIC, STEP, build_case

pyegret = tracking_backend(_pyegret, GEOMETRIC)
cppegret = tracking_backend(_cppegret, GEOMETRIC)
cpp_canonical2 = tracking_backend(_cppegret, "canonical2")

ATOL = 1.0e-12
DELTA_SCAN = np.linspace(-1.0e-2, 1.0e-2, 11)
PLOTTED_CASES = ("quad_tilt_kick", "dipole_cf", "sextupole@symplectic4")
IDX_PX, IDX_PY, IDX_DELTA = 1, 3, 5


def canonical_input(delta: float) -> np.ndarray:
    """Canonical vector of the geometric input at the given delta."""
    vec = np.zeros(6)
    vec[:4] = INPUT_GEOMETRIC
    vec[[IDX_PX, IDX_PY]] *= 1.0 + delta
    vec[IDX_DELTA] = delta
    return vec


def track(module, name: str, delta: float):
    """Final canonical vector and Jacobian of a case."""
    elem = build_case(name, module)
    cood0 = module.Coordinate(canonical_input(delta))
    vec = np.asarray(elem.transfer(cood0, None, None, STEP)[0].vector)
    return vec, np.asarray(elem.transfer_matrix(cood0, STEP))


# %% [markdown]
# ## Case 1: backend parity of every case at several `delta`

# %%
worst = 0.0
for name in CASE_BUILDERS:
    for delta in (0.0, 5.0e-3, -1.0e-2):
        vec_py, tmat_py = track(pyegret, name, delta)
        vec_cpp, tmat_cpp = track(cppegret, name, delta)
        worst = max(worst, np.max(np.abs(vec_py - vec_cpp)), np.max(np.abs(tmat_py - tmat_cpp)))
print(f"{len(CASE_BUILDERS)} cases: worst py/cpp difference = {worst:.2e}")
assert worst < ATOL

# %% [markdown]
# ## Case 2: `geometric` agrees with `canonical2` at `delta = 0` (transverse), and the difference grows with `delta`

# %%
for name in CASE_BUILDERS:
    vec_g, _ = track(cppegret, name, 0.0)
    vec_c, _ = track(cpp_canonical2, name, 0.0)
    keep = [0, 1, 2, 3, 5]
    assert np.max(np.abs(vec_g[keep] - vec_c[keep])) < ATOL, name

fig, ax = plt.subplots(figsize=(7.0, 4.0))
for name in PLOTTED_CASES:
    diff = []
    for delta in DELTA_SCAN:
        vec_g, _ = track(cppegret, name, delta)
        vec_c, _ = track(cpp_canonical2, name, delta)
        diff.append(abs(vec_g[0] - vec_c[0]))
    ax.semilogy(DELTA_SCAN, np.maximum(diff, 1.0e-20), "o-", label=name)
ax.set_xlabel("delta")
ax.set_ylabel("|x(geometric) - x(canonical2)| [m]")
ax.legend()
ax.grid(alpha=0.3)
