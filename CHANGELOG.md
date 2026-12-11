# Changelog

All notable changes to egret are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/). Versions follow
[Semantic Versioning](https://semver.org/spec/v2.0.0.html), with the caveat that the project is still in the 0.x series,
where a minor-version bump may contain breaking changes. Entries for releases up to 0.3.2 are reconstructed from the git
history and tags; commit hashes are given in parentheses.

## [Unreleased]

### Removed

- `.github/copilot-instructions.md`, superseded by `AGENTS.md`.

### Documentation

- Document the branch workflow (topic branches squash-merged to `devel`, `main` fast-forwarded from `devel`) in `AGENTS.md`.

## [0.3.3] - 2026-12-11

### Changed

- Add GPL-3.0-or-later license headers to tests and bump the version to 0.3.3 (3c42e49).
- Build wheels into the local `dist/` directory (d76607b).

### Fixed

- Apply the 1/(1+delta) factor to the dispersion momentum derivative in the quadrupole (c2c1d3f).

## [0.3.2] - 2026-11-03

### Added

- Quadrupole steering realized as a magnetic-center offset (a5766c2).
- Parity notebooks for Drift, Octupole, and Lattice/Ring (88c5c15, 27264a2, ad1d414).
- Synthetic double-bend cell test with flipped quadrupole polarities (a31483a).
- Alignment tests checking element offsets and longitudinal offset against analytic maps (1b2cc68).
- pytest CI suites for each element test notebook (003210a).

### Fixed

- Dipole rejects a zero bending angle and keeps `rho` consistent with length and angle (e4423b5).
- Steering integrates `transfer_array` correctly and accepts a tuple kick (e9858af).
- Python midpoint and RK4 dispersion and tilt in the multipole (d8efe85).
- Declare scipy and latticejson as runtime dependencies (e6d96ae).

## [0.3.1] - 2026-11-02

### Added

- Ring `update` returns the convergence status (138f925).
- Steering kick added to the quadrupole (a16215f).
- Envelope validates array inputs and aligns eigenmode estimation (24e1cc8).
- Parity notebooks for core objects and a jupytext workflow for egret tests (85d3957, 6eb4cc1).
- CI installs Eigen3 and GSL on Ubuntu (e853f8f).

### Fixed

- `transfer` passes T and phase advances to the endpoint `EnvelopeArray` in `transfer_array` (8f587a1).
- C++ `CoordinateArray` interpolation aligned with the Python reference (d30c10e).

### Documentation

- Add `AGENTS.md` for AI coding agents and align the egret instructions and README (3f5fa2e, eee9fda).

## [0.3.0] - 2026-06-15

### Added

- Repository guidance for AI coding agents (`CLAUDE.md`, `.github/copilot-instructions.md`).

### Changed

- Dependency tables added to `CLAUDE.md` and `README.md` (276270e).

## [0.2.2] - 2026-05-15

### Added

- Betatron phase advance added to the envelope class.
- Integration method option for nonlinear multipoles, with RK4 and symplectic integrators.
- Transfer from `s` implemented in Python and in the C++ backend.
- Alignment errors applied to transfer matrices and dispersion.

### Fixed

- Dispersion calculation, betatron phase advance, and COD calculation.
- Radiation integrals.

## [0.2.x and earlier] - 2025

Summary of the early development history; these commits predate the detailed log above.

- **0.2.1 (2025-12-27):** minor bug fixes.
- **0.2.0 (2025-12-11):** Python/C++ wrapper cleanup, elements and envelope work, and bug fixes.
- **0.1.x (2025-10 to 2025-11):** core classes (`Coordinate`, `Envelope`, `Dispersion`, element classes), transfer
  matrices, dispersion and radiation integrals, coupled-motion treatment, the C++ backend with pybind11 bindings, and
  GPL-3.0 license headers for the C++ sources.
- **Before 0.1.x (2025-09 to 2025-10):** initial commit, drift and dipole transfer matrices, and the first magnet elements.
