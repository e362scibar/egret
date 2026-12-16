# tests/test_linear_magnet_basis_ci.py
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

"""CI checks of the linear-magnet basis functions C, S, T and W against exact rational Taylor series."""

from __future__ import annotations

from fractions import Fraction
from math import factorial

import pytest

import egret.cpp as _cppegret
import egret.python as _pyegret
from _ci_helpers import canonical2_backend

# The suites below check the strict second-order maps, so their backends start with canonical2 tracking.
cppegret = canonical2_backend(_cppegret)
pyegret = canonical2_backend(_pyegret)

BACKENDS = [cppegret, pyegret]
SERIES_TERMS = 60
RELATIVE_TOLERANCE = 1.0e-13
LENGTH = 0.5
ANGLE = 1.0e-2
# Horizontal focusing strengths K = k1 + h^2 spanning k s^2 from ~1e-9 to ~4 on both sides of the series/closed-form
# switch, and negative K for the defocusing branch.
K1_VALUES = [-4.0, -0.5, -1.0e-3, 0.0, 1.0e-9, 1.0e-6, 1.0e-3, 0.05, 0.3, 0.9, 1.5, 4.0]


def basis(k: Fraction, s: Fraction) -> tuple[Fraction, Fraction, Fraction, Fraction]:
    """Exact C, S, T, W from their Taylor series in z = k s^2 (rational arithmetic)."""
    z = k * s * s

    def series(offset: int) -> Fraction:
        return sum(((-z) ** n) / factorial(2 * n + offset) for n in range(SERIES_TERMS))

    return series(0), s * series(1), s * s * series(2), s**3 * series(3)


def close(value: float, reference: Fraction) -> bool:
    """Whether a float agrees with the exact reference to the relative tolerance."""
    return abs(Fraction(value) - reference) <= RELATIVE_TOLERANCE * abs(reference)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("k1", K1_VALUES)
def test_dipole_horizontal_basis_matches_exact_series(backend, k1: float) -> None:
    dip = backend.Dipole("B", LENGTH, ANGLE, k1=k1)
    curvature = Fraction(ANGLE) / Fraction(LENGTH)
    k = Fraction(k1) + curvature * curvature
    c, s, t, w = basis(k, Fraction(LENGTH))
    tmat = dip.transfer_matrix()
    assert close(tmat[0, 0], c)
    assert close(tmat[0, 1], s)
    assert close(tmat[0, 5], curvature * t)
    assert close(tmat[4, 5], -curvature * curvature * w)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("k1", [value for value in K1_VALUES if value != 0.0])
def test_quadrupole_basis_matches_exact_series(backend, k1: float) -> None:
    quad = backend.Quadrupole("Q", LENGTH, k1)
    c_x, s_x, _, _ = basis(Fraction(k1), Fraction(LENGTH))
    c_y, s_y, _, _ = basis(-Fraction(k1), Fraction(LENGTH))
    tmat = quad.transfer_matrix()
    assert close(tmat[0, 0], c_x)
    assert close(tmat[0, 1], s_x)
    assert close(tmat[2, 2], c_y)
    assert close(tmat[2, 3], s_y)
