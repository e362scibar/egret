# AGENTS.md

Guidance for AI coding agents working in this repository.

## Overview

Egret is a beam-dynamics simulation library for particle accelerators. It exposes a Python API backed by a C++ numerical core (`cppegret`, built via pybind11 + scikit-build-core). The Python package is at `egret/` and the C++ sources are under `cpp/`.

## Environment

- **Python**: 3.10+
- **C++ compiler**: C++20-compatible (e.g. GCC 12+)
- **Build backend**: scikit-build-core (PEP 517); CMake source dir is `cpp/`

### C++ dependencies (build-time)

| Library | Version | Notes |
|---------|---------|-------|
| Eigen3 | ≥ 3.3 | Linear algebra throughout (`find_package(Eigen3 3.3 REQUIRED)`) |
| GSL (GNU Scientific Library) | any | ODE integration and numerical routines |
| CMake | ≥ 3.20 | Build system |
| OpenMP | — | Optional; enabled with `-DUSE_OPENMP=ON` |

### Python dependencies

| Package | Runtime | Build-time | Notes |
|---------|---------|------------|-------|
| numpy | ✓ | ✓ | Array I/O and numerical interface |
| latticejson | ✓ | | LatticeJSON ring file parsing |
| pybind11 ≥ 3.0 | | ✓ | C++/Python binding generator |
| scikit-build-core ≥ 0.11.6 | | ✓ | PEP 517 build backend |
| scipy | | ✓ | Used during the build process |
| wheel, setuptools | | ✓ | Standard packaging tools |

## Architecture

### Three-layer element design

Every accelerator element type (`Drift`, `Steering`, `Dipole`, `Quadrupole`, `Sextupole`, `Octupole`, `NonlinearMultipole`, `Lattice`, `Ring`, …) exists in three parallel layers:

1. **`egret/base/<type>.py`** — Abstract base class with `@abstractmethod` interface only. No numerics.
2. **`egret/python/<type>.py`** — Pure-Python reference implementation.
3. **`egret/cpp/<type>.py`** — Thin Python wrapper owning `self.instance` (the C++ pybind11 object from `cppegret`). Inherits from both the `base/` ABC and `egret/cpp/object.py::Object`.

`egret/__init__.py` does `from .cpp import *`, so consumers always get the C++ backend.

### C++ core (`cpp/`)

- `cpp/src/bindings.cpp` — pybind11 module definition; exposes all C++ types and `IntegrationMethod` enum to Python.
- `cpp/include/egret/` — public headers; one header per element type.
- `cpp/src/` — implementations; `ring.cpp` and `lattice.cpp` own ring-level operations (closed-orbit finding, radiation integrals, tunes).
- `egret_core` is built as a static library; `cppegret` (the pybind11 module) links it. Consumers of the installed package only need the `.so`.
- GSL is linked into `egret_core` for numerical routines (e.g., ODE integration); Eigen3 is used for linear algebra throughout.

### Integration methods

Elements accept a `method` parameter via `Element.INTEGRATION_METHODS`: `'midpoint'`, `'rk4'`, `'symplectic1'`, `'symplectic2'`, `'symplectic4'`. Default is `'symplectic4'`. Under `canonical_rigor`, elements with a closed-form map (`Drift`, `Dipole` with `k1 = 0`, thick `Steering`) ignore the method and `ds` in `map_vector` / `transfer_matrix`.

### Ring loading

`Ring.read_json(path)` parses a LatticeJSON file using the `latticejson` package and constructs the element list. The internal `_make_elements` / `_make_lattice` class methods handle nested lattice structures.

### Extending with a new element type

Add the element in all three layers (`base/`, `python/`, `cpp/`), add C++ header + source under `cpp/include/egret/` and `cpp/src/`, register the pybind11 binding in `cpp/src/bindings.cpp`, and export from `egret/cpp/__init__.py`.

### Tests

| File | Purpose |
|------|---------|
| `tests/test_pyegret_trampoline.py` | Verifies Python subclasses can override `transfer_matrix` / `transfer_matrix_array` through the pybind11 trampoline |
| `tests/test_pyegret_pickle.py` | Pickle round-trip tests for element objects |
| `tests/test_*_parity.ipynb` | Element and array parity notebooks (Python vs C++), for exploration and plots; not run by pytest |
| `tests/test_*_ci.py` | Pytest counterparts of the notebooks (analytic checks, parity, regressions, validation); run in CI with `pytest tests/` |
| `tests/test_parity_cli_quadrupole.py` | Quadrupole parity against the `egret_cli` C++ binary (skipped if not built) |

#### Notebook-based feature tests

Notebook-based feature tests for egret must be placed directly under `tests/`, not in the parent `codcorrvbpm/notebooks/` directory.

- Use Jupytext-paired notebook files and edit the paired `.py` file.
- Keep `.py` and `.ipynb` synchronized with `jupytext --sync tests/<name>.ipynb`.
- Use notebooks for exploratory/feature validation flows; keep `pytest` tests for automated CI checks. The pytest suite in `tests/` runs in CI (`.github/workflows/ci.yml`).
- When egret code is added or changed, add/update corresponding notebook tests in `tests/` as needed.
- Include concise `print`/`display` cells that show key object states and intermediate values.
- Add plots when useful to validate behavior or visualize parity between `pyegret` and `cppegret`.
- Use the dedicated conda test environment declared in `tests/environment.yml` (environment name: `egret`).
- Before commit, ensure notebook outputs are stripped by `nbstripout` (configured via `.gitattributes`).

#### Lattice scope for tests

- As a rule, do not use the full SPring-8-II lattice in egret tests.
- Prefer unit-scale test inputs: single elements and short synthetic lattices built specifically for the test.
- Use SPring-8-II lattice data only for explicit integration/compatibility scenarios, and keep such cases clearly separated.

#### Systematic class-level test coverage

For each public class, cover tests in a structured way:

1. Construction and parameter validation.
2. Core transfer/physics behavior on simple coordinates.
3. Integration-method variants (`midpoint`, `rk4`, `symplectic1`, `symplectic2`, `symplectic4`) where applicable.
4. Array/batch APIs (`*_array`) and shape/consistency checks.
5. Python vs C++ parity for numerically equivalent paths.

For parity tests, compare:

- `egret.python` (`pyegret`) implementation results, and
- `egret.cpp` (`cppegret`) implementation results,

and require numerical equivalence within an explicit tolerance.

Setter/getter policy:

- Do not add trivial tests that only set and read back a stored value.
- Add setter/getter tests when accessors perform non-trivial computation, normalization, validation, or have side effects.

## Coordinates and Hamiltonian (v0.4.0, `geometric` added in v0.4.1, `canonical_fixed_delta` added in v0.4.2)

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
  - `geometric` (v0.4.1): the maps of v0.3.3. Each leaf works in `(x, x', y, y')` with `x' = px/(1 + delta)`, `z` and `delta` unchanged, strengths
    `k/(1 + delta)`, dipole radius `rho (1 + delta)`, edge angles ignored. `Element` converts at the dispatch boundary; the 6x6 Jacobian is in canonical
    variables and the canonical dispersion is `eta_px = (1 + delta) eta_x' + x'`. Leaves implement `geometric_*` hooks (Python `_geometric_*`).
    The `Steering` and `Dipole` dispersions are the exact `delta` derivatives of their maps and the multipole Jacobians are exact derivatives of the map (analytic for symplectic methods, central differences for midpoint/rk4; v0.3.3 had inexact ones). The v0.3.3 reference data live in `tests/reference/`.
  - The two agree at linear order about the origin (the second-order expansion of the exact Hamiltonian is the `canonical2` one plus the
    phase slip).
- `Dispersion` is `[eta_x, eta_px, eta_y, eta_py, eta_z, 0]`; the additive element dispersion is the `delta` column of the transfer matrix.
  `Ring.update(delta)` finds the closed orbit over `(x, px, y, py)` at fixed `delta`.

## Common Commands

### Build wheel (recommended)

```bash
python -m build -w -o dist
pip install dist/egret-*.whl
```

### Build C++ extension manually (development / iteration)

```bash
cd cpp
PYBIND11_DIR=$(python -m pybind11 --cmakedir)
cmake -S . -B build -DBUILD_PYEXT=ON -Dpybind11_DIR="$PYBIND11_DIR"
cmake --build build -j4
# Make the extension importable without installing:
export PYTHONPATH=$(pwd)/..:$(pwd)/build:$PYTHONPATH
```

Optional CMake flags:
- `-DUSE_OPENMP=ON` — Enable OpenMP (Linux only; disabled on macOS CI)
- `-DWARNINGS_AS_ERRORS=ON` — Treat warnings as errors (local dev)

Example for local dev:

```bash
cmake -S . -B build -DBUILD_PYEXT=ON -DUSE_OPENMP=ON -DWARNINGS_AS_ERRORS=ON -Dpybind11_DIR="$PYBIND11_DIR"
```

### Run tests

Before running tests in the `egret` conda environment, build and install the package into that same environment:

```bash
python -m build -w -o dist
python -m pip install --force-reinstall dist/egret-*.whl
```

```bash
# Python-level and C++ parity tests (run from the egret root against the installed package)
pytest tests/ -q

# Single test
python -m pytest tests/test_pyegret_trampoline.py::test_transfer_and_transfer_array_trampoline -q
```

### Sync version before release

```bash
python scripts/sync_version.py --version-file egret/version.py --pyproject pyproject.toml
```

The canonical version lives in `egret/version.py`; `pyproject.toml` is derived from it. The C++ `version.hpp` is generated by CMake from `version.hpp.in` using the version in `pyproject.toml`.

## Branch Workflow

- `main`: stable. Only fast-forwarded from `devel` (`git merge --ff-only devel`); never commit directly.
- `devel`: interim. Receives work only by squash merge of a topic branch (one squashed commit per stage).
- Topic branches: cut a new branch from `devel` for each stage (e.g. `feat/egret-6d-coordinates-step1`). The long-lived `work` branch no longer exists.
- After a squash merge, delete the topic branch from both local and every remote (`origin`, `github`): `git branch -D <name>` and `git push <remote> --delete <name>`. Squash merges leave the branch looking unmerged, so `-D` is required.
- This repository is a submodule of `codcorrvbpm`. The parent must reference the squashed commit on this repository's `devel`, so merge and push here first.
- A stage whose build or tests are broken stays on its topic branch; merge to `devel` only when the build and tests pass.

## Code Style

### Language

Always write in US English for code comments, commit messages, display text in code (strings, labels, messages), and documentation.

### Commit Messages

Use [Conventional Commits](https://www.conventionalcommits.org/) format:

```text
<type>(<scope>): <short summary>
```

Common types: `feat`, `fix`, `docs`, `refactor`, `test`, `chore`, `perf`, `ci`.

### General

- **File encoding**: UTF-8. **Line endings**: LF.
- **No magic numbers**: replace numeric literals with named constants.
- **No hardcoded secrets**: never embed credentials, API keys, or passwords in source code.
- **Logging**: never leave debug `print` statements in production code. Use the `logging` module (Python) or `spdlog` (C++) with explicit log levels.

### License Header

Every source file under `egret/` (C++, Python, and test files, including Jupytext-paired notebooks) must begin with the GPL-3.0-or-later license header. Copy the header from `egret/python/dipole.py` and adjust the following:

- **First line**: the file path relative to `egret/` (e.g., `# tests/test_dipole_parity.py`; `//` for C++).
- **Copyright**: `Copyright (C) <year> Hirokazu Maesaka (RIKEN SPring-8 Center)`, using the year the file was created.
- **Jupytext-paired `.py` files**: place the header after the YAML block and wrap it in a `# %% [markdown]` cell so the notebook starts with it. Edit the `.py` file, then run `jupytext --sync`.

### Naming Conventions

| Construct                    | Convention             |
| ---------------------------- | ---------------------- |
| Variables and functions      | `snake_case`           |
| Classes and types            | `PascalCase`           |
| Constants and enum values    | `SCREAMING_SNAKE_CASE` |
| C++ private member variables | `trailing_underscore_` |

### Floating-Point Literals

Always write a decimal point in floating-point literals, even for whole numbers (`1.0`, not `1`).

### Python

- All method signatures must include type hints for every parameter and the return type.
- Add docstrings where appropriate; use Google style.

### C++

- All C++ code must be compatible with GNU++20 (`-std=gnu++20`).
- Format with `clang-format`. Indentation: 4 spaces; no tabs. Line length: 120 characters.
- Never collapse `if`/`else`/`for`/`while` onto one line; never write a function body on a single line.
- Use `#pragma once` as the include guard.
- No raw owning pointers; use `std::unique_ptr` (default) or `std::shared_ptr` (shared ownership only).
- Use `nullptr`, mark `override`/`final` on virtual functions, apply `noexcept` where applicable.
- Prefer `enum class`, brace initialization `{}`, and `auto` where the type is clear.
- Never use `#define` for constants; use `constexpr`. Use `static_assert` for compile-time checks.
- Mark single-argument constructors `explicit`.
- Public APIs (classes, methods, free functions, non-obvious member variables) must be documented with Doxygen-style comments (`/** … */` or `/// …`).

### Testing

Write unit tests for all public APIs; add or update tests with every new feature or bug fix.

- **C++**: use GoogleTest (`ASSERT_*` / `EXPECT_*`, fixtures, parameterized tests).
- **Python**: use `pytest` (fixtures, `@pytest.mark.parametrize`).
