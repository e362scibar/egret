# Egret

- Egret is a general-purpose beam dynamics simulation code.
- Egret stands for Energetic General Research in Energetic-beam Tracking.
- Author: Hirokazu Maesaka (RIKEN SPring-8 Center)

## Dependencies

### C++ (build-time)

| Library | Version | Notes |
|---------|---------|-------|
| Eigen3 | ≥ 3.3 | Linear algebra throughout |
| GSL (GNU Scientific Library) | any | ODE integration and numerical routines |
| OpenMP | — | Optional; enables parallel tracking (`-DUSE_OPENMP=ON`) |
| CMake | ≥ 3.20 | Build system |
| C++20-compatible compiler | — | e.g. GCC 12+, Clang 14+ |

On Ubuntu/Debian:
```bash
sudo apt install libeigen3-dev libgsl-dev cmake ninja-build
```
On macOS (Homebrew):
```bash
brew install eigen gsl cmake ninja
```

### Python (runtime)

| Package | Notes |
|---------|-------|
| numpy | Array I/O and numerical interface |
| latticejson | LatticeJSON ring file parsing (`Ring.read_json()`) |

### Python (build-time only)

| Package | Notes |
|---------|-------|
| pybind11 ≥ 3.0 | C++/Python binding generator |
| scikit-build-core ≥ 0.11.6 | PEP 517 build backend (drives CMake) |
| scipy | Used during the build process |
| wheel, setuptools | Standard packaging tools |

## Building (developer notes)

This package uses CMake + pybind11 for the C++ core and `scikit-build-core` as
the PEP 517 build backend. The C++ sources live under the `cpp/` directory and
are built automatically when creating a wheel.

Recommended local build (creates a wheel in `dist/`):

```bash
cd /path/to/repo/egret
python -m build -w -o dist
```

Quick smoke test (install the wheel into a fresh venv and verify import):

```bash
python -m venv .venv
source .venv/bin/activate
pip install dist/egret-0.1.6-*.whl
python -c "import egret; print('EGRET', egret.__version__)"
```

Notes:

- `setup.py` has been removed; use the PEP 517 flow above.
- `scikit-build-core` will inject `cmake` and `ninja` into isolated build environments automatically. You do not need to
 include `cmake`/`ninja` in `build-system.requires` of `pyproject.toml`; the project already relies on `scikit-build-core`.
- If you need to run the CMake build manually (development), you can still run
 a CMake build under `egret/cpp` and copy the produced `cppegret` shared object
 into the `egret/` package directory for local testing.

## Coordinates and Hamiltonian (v0.4.0, `geometric` since v0.4.1, `canonical_fixed_delta` since v0.4.2)

- The state is the canonical 6D vector `[x, px, y, py, z, delta]` (`Coordinate`, `Dispersion`, 6xN arrays). Transfer matrices are 6x6;
  `Envelope` stays transverse (4x4) and receives the `[:4, :4]` block.
- `z = s - beta0 c t`, `delta = (E - E0)/(beta0 c P0)`. `beta0` comes from the beam energy (`Element.beam_energy` in eV, set recursively
  and given by `Ring`; `beta0 = 1` if unset). `x' = px/(1 + delta)` and `y' = py/(1 + delta)` are derived
  on demand (`Coordinate.xp`, `Coordinate.yp`).
- `Element.tracking_method` selects the Hamiltonian (set recursively over `Lattice` and `Ring`, kept by `copy()`/`clone()`):
  - `canonical_rigor`: the exact Hamiltonian `H = delta - (1 + h x) P + h x + h^2 x^2/2 + V(x, y)` with
    `P = sqrt(1 + 2 delta + beta0^2 delta^2 - px^2 - py^2)`. A drift, a dipole without a gradient (`k1 = 0`) and a thick steering
    magnet (constant force) have closed-form solutions: `map_vector` and `transfer_matrix` evaluate them in one call (exact Jacobian),
    independent of `ds` and of the integration method (trajectories inside the element, the `*_array` APIs, still follow `ds`).
    Every other element (quadrupole, sextupole, octupole, dipole with `k1 != 0`) is integrated numerically with the element
    integration method: exact drift or exact bend body plus thin kicks for the symplectic methods, classical RK for
    `midpoint`/`rk4` (their Jacobian is approximate). Chromaticity, path length and the transverse kinematics are exact. The result
    converges to the exact map as `ds` shrinks, so strong quadrupoles need a short `ds` (SPring-8-II tunes are off by 7e-3 at `ds = 0.1`
    and 2e-5 at `ds = 0.02`).
  - `canonical_fixed_delta` (default since v0.4.2): the Hamiltonian expanded only in the transverse variables at a fixed momentum deviation
    (`delta` is a constant of motion; dynamics_notes Memo 2026-012). With `P = sqrt(1 + 2 delta + beta0^2 delta^2)`:
    `H = -P + delta + h (1 - P) x + (px^2 + py^2)/(2 P) + (h^2 + k) x^2/2 - k y^2/2 + V_nl(x, y)`, so `x' = px/P` and the focusing
    strength is `k/P`. A quadrupole and a combined-function dipole (`k1 != 0`) have closed-form maps (one call, independent of `ds` and
    of the integration method; the map is exact to first order in the transverse variables for any `delta`, the quadratic path-length
    term is integrated analytically so the 6x6 map is symplectic). Drift, a dipole with `k1 = 0` and a thick steering magnet are
    exactly the `canonical_rigor` maps. Sextupole, octupole and other multipoles are integrated with the fixed-delta drift `x += L px/P`
    plus thin kicks. Differences from `canonical_rigor` are of third order in the amplitude for a quadrupole (and of order `delta^2` in
    the bend plane of a combined-function dipole, whose bend frequency is truncated).
  - `canonical2`: the strict second-order Hamiltonian `H = (px^2 + py^2)/2 + element terms` solved in closed form for linear elements;
    no chromaticity. A dipole has `H = ... + (k1 + h^2) x^2/2 - k1 y^2/2 - h delta x` and `dz/ds = -h x`; other elements leave `z`
    unchanged except for the beta0 phase slip `z' = delta/gamma0^2` when a beam energy is set. Maps agree with v0.3.3 only at `delta = 0`.
  - `geometric` (v0.4.1): the maps of egret v0.3.3, for reproducing and comparing old results. Inside an element the state is
    `(x, x', y, y')` with `x' = px/(1 + delta)`; `z` and `delta` are unchanged (no phase slip or path length), strengths scale as
    `k/(1 + delta)`, and dipole edge angles are ignored. The 6x6 matrices stay canonical. The additive dispersions and the multipole
    Jacobians are the exact derivatives of the maps (v0.3.3 was inexact at `delta != 0`); the `Envelope` stays canonical, so
    emittances at `delta != 0` differ from v0.3.3 by about 0.2 %. See `CHANGELOG.md` for the known differences.
  - The two agree at linear order about the origin (the second-order expansion of the exact Hamiltonian is the `canonical2` one plus the
    phase slip).
- `Dispersion` is `[eta_x, eta_px, eta_y, eta_py, eta_z, 0]`; the additive element dispersion is the `delta` column of the transfer matrix.
  `Ring.update(delta)` finds the closed orbit over `(x, px, y, py)` at fixed `delta`.

## Testing Environment and Notebook Placement

- Use `tests/environment.yml` to create the dedicated test conda environment (name: `egret`).
- Place egret test notebooks directly under `tests/` (not `tests/notebooks/`).
- For test inputs, prefer single elements and short synthetic lattices over the full SPring-8-II lattice.
