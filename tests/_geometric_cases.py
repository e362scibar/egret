# tests/_geometric_cases.py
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

"""Element cases shared by the v0.3.3 reference generator and the geometric-tracking tests.

The builders only use constructor arguments that exist in both v0.3.3 and the current egret, so the same case table
generates the reference data with v0.3.3 and drives the tests.
"""

from __future__ import annotations

import numpy as np

# Geometric input (x, x', y, y') of every case
INPUT_GEOMETRIC = np.array([1.0e-3, 2.0e-4, -5.0e-4, 1.0e-4])
# Relative momentum deviations of the references; 0 checks the agreement with canonical2, the others the 1 / (1 + delta)
DELTAS = (0.0, 5.0e-3, -1.0e-2)
# Step size of the single transfers and of the array transfers
STEP = 0.05
ARRAY_STEP = 0.1

OFFSETS = {"dx": 1.0e-4, "dy": -2.0e-4, "ds": 0.05}
# egret v0.3.3 ignored the longitudinal offset ds of a steering magnet (it applies to every other element now)
TRANSVERSE_OFFSETS = {"dx": OFFSETS["dx"], "dy": OFFSETS["dy"]}

CASE_BUILDERS = {
    "drift": lambda m: m.Drift("e", 0.7),
    "drift_offset": lambda m: m.Drift("e", 0.7, **OFFSETS),
    "steering": lambda m: m.Steering("e", 0.3, 1.0e-4, -2.0e-4),
    "steering_tilt_offset": lambda m: m.Steering("e", 0.3, 1.0e-4, -2.0e-4, tilt=0.3, **TRANSVERSE_OFFSETS),
    "quad_tilt_kick": lambda m: m.Quadrupole("e", 0.5, 2.3, tilt=0.3, kick_x=1.0e-4, kick_y=-2.0e-4),
    "quad_defocus": lambda m: m.Quadrupole("e", 0.5, -2.3),
    "quad_offset": lambda m: m.Quadrupole("e", 0.5, 2.3, kick_x=1.0e-4, kick_y=-2.0e-4, **OFFSETS),
    "quad_zero_gradient_kick": lambda m: m.Quadrupole("e", 0.5, 0.0, kick_x=1.0e-4, kick_y=-2.0e-4),
    "dipole": lambda m: m.Dipole("e", 1.2, 0.15),
    "dipole_cf": lambda m: m.Dipole("e", 1.2, 0.15, k1=-0.7),
    "dipole_cf_focus": lambda m: m.Dipole("e", 1.2, 0.15, k1=0.7),
    "dipole_defocus": lambda m: m.Dipole("e", 1.2, 0.15, k1=-10.0),
    "dipole_offset": lambda m: m.Dipole("e", 1.2, 0.15, k1=-0.7, **OFFSETS),
}

# Integration methods of the nonlinear multipoles; the v0.3.3 maps take the method as an argument of each call
INTEGRATION_METHODS = ("midpoint", "rk4", "symplectic1", "symplectic2", "symplectic4")
METHOD_SEPARATOR = "@"
MULTIPOLE_BUILDERS = {
    "sextupole": lambda m: m.Sextupole("e", 0.3, 40.0, kick_x=1.0e-4, kick_y=-2.0e-4, tilt=0.2, **TRANSVERSE_OFFSETS),
    "octupole": lambda m: m.Octupole(
        "e", 0.3, 2.0e3, k1=1.5, tilt_quad=0.4, kick_x=1.0e-4, kick_y=-2.0e-4, **TRANSVERSE_OFFSETS
    ),
}
CASE_BUILDERS.update(
    {
        f"{name}{METHOD_SEPARATOR}{method}": builder
        for name, builder in MULTIPOLE_BUILDERS.items()
        for method in INTEGRATION_METHODS
    }
)


def integration_method_of(name: str) -> str | None:
    """Integration method encoded in a case name, or None for the elements that have a closed form."""
    method = name.partition(METHOD_SEPARATOR)[2]
    return method or None


def build_case(name: str, module, set_method: bool = True):
    """Build a case element; with set_method the integration method of the case is set on the element."""
    elem = CASE_BUILDERS[name](module)
    method = integration_method_of(name)
    if set_method and method is not None:
        elem.set_integration_method(method)
    return elem


# Synthetic ring of the v0.3.3 comparison: bends, quadrupoles and offset sextupoles with a steering kick
N_CELLS = 8
BEAM_ENERGY_EV = 6.0e9
RING_DELTAS = (0.0, 1.0e-3, -2.0e-3)
RING_STEP = 0.05
QUAD_LENGTH = 0.3
QUAD_K1_F = 1.2
QUAD_K1_D = -1.1
BEND_LENGTH = 1.0
SEXTUPOLE_LENGTH = 0.2
SEXTUPOLE_K2 = 8.0
SEXTUPOLE_OFFSET = 1.0e-3
STEERING_KICK = 1.0e-5
STEERING_LENGTH = 0.1


def make_ring(module):
    """Build the synthetic 8-cell ring; its closed orbit is non-zero because of the sextupole offset and the kick."""
    angle = 2.0 * np.pi / N_CELLS
    elements = []
    for i in range(N_CELLS):
        elements += [
            module.Quadrupole(f"qf{i}", QUAD_LENGTH, QUAD_K1_F),
            module.Drift(f"d1_{i}", 0.4),
            module.Sextupole(f"sx{i}", SEXTUPOLE_LENGTH, SEXTUPOLE_K2, dx=SEXTUPOLE_OFFSET if i == 0 else 0.0),
            module.Dipole(f"b{i}", BEND_LENGTH, angle),
            module.Drift(f"d2_{i}", 0.4),
            module.Quadrupole(f"qd{i}", QUAD_LENGTH, QUAD_K1_D),
            module.Drift(f"d3_{i}", 0.3),
        ]
    elements.append(module.Steering("st", STEERING_LENGTH, kick_x=STEERING_KICK, kick_y=-STEERING_KICK))
    return module.Ring("ring", elements, BEAM_ENERGY_EV)
