# tests/reference/generate_v033_geometric_ring_reference.py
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

"""Generate tests/reference/v033_geometric_ring_reference.json with egret v0.3.3 (not run by pytest).

Usage (see generate_v033_geometric_reference.py for building the v0.3.3 worktree):

    python tests/reference/generate_v033_geometric_ring_reference.py <path-to-v0.3.3-worktree>

For the synthetic ring of tests/_geometric_cases.py and each relative momentum deviation, the reference stores the closed
orbit (x, x', y, y'), the tunes, the initial dispersion (eta_x, eta_x', eta_y, eta_y'), the radiation integrals and the
emittances after Ring.update.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

TESTS_DIR = Path(__file__).resolve().parent.parent
OUTPUT = Path(__file__).resolve().parent / "v033_geometric_ring_reference.json"


def main(worktree: Path) -> None:
    """Update the synthetic ring with v0.3.3 at each delta and write the JSON reference."""
    sys.path.insert(0, str(worktree))
    sys.path.insert(1, str(TESTS_DIR))
    import egret.cpp as v033
    from _geometric_cases import RING_DELTAS, RING_STEP, make_ring

    ring = make_ring(v033)
    reference = {}
    for delta in RING_DELTAS:
        assert ring.update(delta, RING_STEP)
        reference[str(delta)] = {
            "cood0": np.asarray(ring.cood0.vector).tolist(),
            "tune": [ring.tune_x, ring.tune_y],
            "disp0": np.asarray(ring.disp0.vector).tolist(),
            "integrals": [ring.I2, ring.I4, ring.I4u, ring.I4v, ring.I5u, ring.I5v],
            "emittance": [ring.emittance_x, ring.emittance_y],
        }
    OUTPUT.write_text(json.dumps(reference, sort_keys=True))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
