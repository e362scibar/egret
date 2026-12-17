# tests/reference/generate_v033_geometric_reference.py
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

"""Generate tests/reference/v033_geometric_reference.json with egret v0.3.3 (not run by pytest).

Usage (build v0.3.3 in a separate worktree first, e.g. git worktree add <dir> v0.3.3, then build cpp/ with
BUILD_PYEXT=ON and copy cppegret*.so into <dir>/egret/):

    python tests/reference/generate_v033_geometric_reference.py <path-to-v0.3.3-worktree>

The reference stores, per case and delta, the geometric (x, x', y, y') after the element, the 4x4 transfer matrix, the
additive dispersion obtained by starting from a zero dispersion, and the same quantities along the element on a grid.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

TESTS_DIR = Path(__file__).resolve().parent.parent
OUTPUT = Path(__file__).resolve().parent / "v033_geometric_reference.json"


def drift4(length: float) -> np.ndarray:
    """4x4 drift matrix of (x, x', y, y')."""
    mat = np.eye(4)
    mat[0, 1] = mat[2, 3] = length
    return mat


def main(worktree: Path) -> None:
    """Run every case with v0.3.3 and write the JSON reference."""
    sys.path.insert(0, str(worktree))
    sys.path.insert(1, str(TESTS_DIR))
    import egret.cpp as v033
    from _geometric_cases import (
        ARRAY_STEP,
        CASE_BUILDERS,
        DELTAS,
        INPUT_GEOMETRIC,
        STEP,
        build_case,
        integration_method_of,
    )

    reference = {}
    for name in CASE_BUILDERS:
        method = integration_method_of(name)
        extra = () if method is None else (method,)
        for delta in DELTAS:
            elem = build_case(name, v033, set_method=False)
            cood = v033.Coordinate(INPUT_GEOMETRIC.copy(), 0.0, 0.0, delta)
            cood_end, _, disp_end = elem.transfer(cood, None, v033.Dispersion(np.zeros(4), 0.0), STEP, *extra)
            cood_arr, _, disp_arr = elem.transfer_array(
                cood, None, v033.Dispersion(np.zeros(4), 0.0), ARRAY_STEP, True, *extra
            )
            tmat_arr, s_arr = elem.transfer_matrix_array(cood, ARRAY_STEP, True, *extra)
            # v0.3.3 transfer_matrix ignored the longitudinal offset ds of the element; the tracking applies it as
            # D(-ds) M D(ds), which is what egret >= 0.4 returns
            offset_in, offset_out = drift4(elem.ds), drift4(-elem.ds)
            tmat_parent = offset_out @ np.asarray(elem.transfer_matrix(cood, STEP, *extra)) @ offset_in
            tmat_arr_parent = offset_out @ np.asarray(tmat_arr) @ offset_in
            reference[f"{name}|{delta}"] = {
                "vec": np.asarray(cood_end.vector).tolist(),
                "tmat": tmat_parent.tolist(),
                "disp": np.asarray(disp_end.vector).tolist(),
                "arr_vec": np.asarray(cood_arr.vector).tolist(),
                "arr_disp": np.asarray(disp_arr.vector).tolist(),
                "arr_tmat": tmat_arr_parent.tolist(),
                "arr_s": np.asarray(s_arr).tolist(),
            }
    OUTPUT.write_text(json.dumps(reference, sort_keys=True))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
