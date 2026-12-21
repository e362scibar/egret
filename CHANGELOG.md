# Changelog

All notable changes to egret are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/). Versions follow
[Semantic Versioning](https://semver.org/spec/v2.0.0.html), with the caveat that the project is still in the 0.x series,
where a minor-version bump may contain breaking changes. Entries for releases up to 0.3.2 are reconstructed from the git
history and tags; commit hashes are given in parentheses.

## [0.4.2] - 2026-12-21

Highlights: the `canonical_fixed_delta` tracking method, now the default (the Hamiltonian expanded only in the transverse variables at a
fixed momentum deviation), with one-shot closed-form maps for quadrupoles and combined-function dipoles, and one-shot
closed-form `canonical_rigor` maps for drifts, dipoles without a gradient and thick steering magnets (SPring-8-II one-turn
`transfer` is about 3x faster under `canonical_rigor` and about 4x faster under `canonical_fixed_delta`, with no change of the
`canonical_rigor` tunes, optics or radiation integrals).

### Added

- New tracking method `canonical_fixed_delta` (`Element.tracking_method = "canonical_fixed_delta"`): the Hamiltonian is
  expanded only in the transverse variables with the momentum deviation as a constant parameter (dynamics_notes
  Memo 2026-012), so the focusing strength becomes `k / P` and `x' = px / P`. `Quadrupole` (with tilt and steering coil
  kicks) and `Dipole` with `k1 != 0` have one-shot closed-form maps with the exact Jacobian (`fixed_delta_map`,
  `fixed_delta_jacobian`), independent of `ds` and of the integration method; the quadratic path-length term is
  integrated analytically, so the 6D map is symplectic. `Drift`, `Steering` and `Dipole` with `k1 == 0` keep the
  `canonical_rigor` maps. `Sextupole`, `Octupole` and `NonlinearMultipole` are stepped with the fixed-delta drift
  (`midpoint`/`rk4` use the fixed-delta equations of motion). The `*_array` APIs of the closed-form elements evaluate
  the closed form at every position.

### Changed

- **The default tracking method is now `canonical_fixed_delta`** (it was `canonical_rigor`). Quadrupoles and
  combined-function dipoles are closed-form maps, so the tunes and optics no longer depend on `ds`; the SPring-8-II
  tune error with respect to the exact map is about 2e-9 at any `ds` (`canonical_rigor` needs `ds <= 0.02` for 2e-5),
  and the chromaticity differs by about 0.01. Amplitude-dependent terms of the quadrupoles are dropped (third order in
  the amplitude), and the bend plane of a combined-function dipole has an error of order `delta^2`. Set
  `tracking_method = "canonical_rigor"` to recover the exact Hamiltonian. Stored results computed with the previous
  default differ at these levels.
- `canonical_rigor`: `Drift` and a `Dipole` without a quadrupole component (`k1 == 0`) are the exact force-free body,
  so `map_vector` and `transfer_matrix` now evaluate them in one closed-form call instead of `ceil(L / ds)` steps. The
  result no longer depends on `ds` or on `integration_method` (MIDPOINT and RK4 now also give the exact map and the
  exact Jacobian for these elements); it agrees with the stepped result to rounding. Trajectories inside an element
  (`map_vector_array`, `transfer_matrix_array`) still follow `ds`. Elements with a transverse force are unchanged.
- `canonical_rigor`: a thick `Steering` (constant force) is also evaluated in closed form. The momentum is linear in
  `s` and `P^2` is a quadratic, so `x`, `y` and `z` follow from a square-root difference and one arc angle
  (`rigor_steering_map` / `rigor_steering_jacobian`, with the exact Jacobian by forward-mode differentiation). Below a
  total kick of 1e-8 rad it falls back to a symplectic drift-kick-drift composition, because the closed form divides by
  the force. Quadrupoles and higher multipoles have no closed form under the exact Hamiltonian and still use steps.

## [0.4.1] - 2026-12-17

Highlights: the `geometric` tracking method, which reproduces the maps of egret v0.3.3, as a third `tracking_method`,
with exact `delta` derivatives of the additive dispersions and exact multipole Jacobians (these deliberately differ
from v0.3.3; see Known differences). Also: `partial_element_from_s` kick fixes and tests of partial elements.

### Added

- `Element.tracking_method = 'geometric'` (C++ `TrackingMethod::GEOMETRIC`): the geometric maps of v0.3.3 for `Drift`,
  `Steering`, `Quadrupole`, `Dipole`, `Sextupole`, `Octupole` and `NonlinearMultipole`. Inside an element the state is
  `(x, x', y, y')` with `x' = px / (1 + delta)`; `z` and `delta` are unchanged (no phase slip, no path length), and
  the strengths scale as `k / (1 + delta)` (a dipole has the radius `rho (1 + delta)`). The canonical state is
  converted at the `Element` dispatch boundary, so `Coordinate`, `Dispersion`, `Envelope`, the 6x6 transfer matrices
  (canonical variables, `J_c = S(g_out) J_g S(g_in)^-1`) and `Ring.update` work unchanged; the default stays
  `canonical_rigor`. Leaf classes provide `geometric_map_vector(_array)` and `geometric_local_transfer_matrix(_array)`
  (Python: `_geometric_*`); a custom leaf without them raises an error under `geometric`.
- The longitudinal offset `ds` of an element is applied as the geometric drift `x += L px / (1 + delta)` under
  `geometric`.
- `tests/_ci_helpers.tracking_backend(module, method)`, v0.3.3 reference data
  (`tests/reference/v033_geometric*_reference.json` and their generators) and the tests
  `test_geometric_v033_ci.py`, `test_geometric_ring_v033_ci.py` and `test_geometric_parity` (pyegret/cppegret parity).

### Changed

- The geometric dipole radiation integrals use the dispersion slope `eta_x' = (eta_px - x') / (1 + delta)`.
- `Ring.C_q` and `Ring.m_e_eV` of `egret.python` now equal the C++ values (`3.83193864e-13`, `510998.95`); the
  emittance of `pyegret` changes by about 1e-5 relative.

### Fixed

- `partial_element_from_s` of `Steering`, `Quadrupole` and (pyegret) `NonlinearMultipole` kept the full kick of the
  magnet for the shortened length. The kick is the total angle of the magnet, so the partial element now carries the
  same fraction of it as its length. For a quadrupole with a gradient the kick is realized by a shifted magnetic
  center of the whole element, so a part of it remains an approximation of the rest of the whole element.
- `geometric` `Sextupole`, `Octupole` and `NonlinearMultipole`: the Jacobian (the transverse 4x4 block and the additive
  dispersion, i.e. the `delta` column) is now the exact derivative of the integrated map. The symplectic methods use
  the analytic Jacobian of the drift-kick composition; `midpoint` and `rk4` use central differences of the step map
  (step 1e-6, accuracy about 1e-9), which also includes the `delta` dependence of their intermediate strengths. The
  matrices therefore differ from the linearized step matrices of v0.3.3 (up to about 1e-2 for the test multipoles),
  and the `1 / (1 + delta)` factor missing in v0.3.3 and v0.4.1 is included.
- `geometric` `Steering`: the additive dispersion is now `-kick / (1 + delta)^2`, the exact `delta` derivative of the map
  `kick / (1 + delta)` (v0.3.3 and v0.4.1 lacked one factor `1 / (1 + delta)`, an error of about 2e-6 at
  `delta = 5e-3`).
- `geometric` `Dipole`: the additive dispersion is now the exact `delta` derivative of the map
  `M(delta) v + eta0(delta) delta`, i.e. `eta0 + delta d(eta0)/d(delta) + M'(delta) v`. v0.3.3 (and v0.4.1) lacked
  the term `delta d(eta0)/d(delta)`, which made the dispersion and the `delta` column of the canonical Jacobian wrong
  by about 1e-3 at `delta = 5e-3`. Results at `delta = 0` are unchanged; at `delta != 0` the dipole dispersion no
  longer reproduces v0.3.3.

### Known differences from v0.3.3

- The additive dispersions of `Steering`, `Dipole` and the multipoles at `delta != 0` were not the exact `delta` derivatives of
  their maps in v0.3.3 and v0.4.1; they are exact since the fixes listed under Fixed above (quadrupoles always were). The nonlinear multipoles' Jacobian is the exact derivative of the map (v0.3.3 used a linearized step matrix).
- v0.3.3 `Steering` ignored the longitudinal offset `ds`; v0.4 applies it. v0.3.3 `transfer_matrix` also ignored `ds`
  for every element.
- The envelope of v0.4 is canonical `(x, px)`, so emittances at `delta != 0` differ from v0.3.3 by about 0.2 %.
- v0.3.3 had two coupled-optics bugs fixed in v0.4.0 (`sqrt(chi)` instead of `chi` in the eigenmode decomposition of
  `Envelope`/`EnvelopeArray`, and an aliasing bug in `Envelope::transfer`). Stored v0.3.3 results of coupled rings
  (the seed-76 error ring: `emittance_x` 762 pm rad, gross tune 106.63) are therefore not reproduced: `geometric`
  gives 724.8 pm rad and 108.107, identical to a v0.3.3 build with those fixes.

## [0.4.0] - 2026-12-17

Highlights: canonical 6D coordinates `[x, px, y, py, z, delta]` throughout, the integration method as a property of each
element, and two tracking methods (`canonical2` and the new default `canonical_rigor`) with an optional beam energy.

### Added

- `Element.tracking_method` (`'canonical2'` or `'canonical_rigor'`, C++ `Element::TrackingMethod`) and
  `Element.beam_energy` [eV] (optional; `Element.beta0` is derived from it, 1 if unset), set recursively over
  `Lattice` and `Ring` and kept by `clone()`/`copy()`/`partial_element_from_s()`. `Ring` gives its energy to every
  element. `canonical2` is the existing strict second-order tracking;
  `canonical_rigor` is the exact-Hamiltonian tracking described below. Leaf classes now implement `canonical2_map_vector(_array)` and
  `canonical2_local_transfer_matrix(_array)` (Python: `_canonical2_*`), and `Element` dispatches on the tracking method.
  Custom leaf subclasses that overrode `map_vector(_array)` should override the `canonical2_*` hooks instead.
- `canonical_rigor` tracking for the straight elements (`Drift`, `Steering`, `Quadrupole`, `Sextupole`, `Octupole`):
  the equations of motion of the exact Hamiltonian `H = delta - P + V(x, y)` with
  `P = sqrt(1 + 2 delta + beta0^2 delta^2 - px^2 - py^2)` (beta0 from the beam energy) are integrated numerically for
  every element, linear ones included, with the integration method of the element. The symplectic methods compose the
  exact drift with thin kicks of the transverse force (drift-kick-drift for `symplectic2`, Yoshida for
  `symplectic4`); `midpoint` and `rk4` integrate the full equations of motion and use the Jacobian of the
  second-order symplectic step as an approximation. Leaf classes provide the force through `rigor_field(x, y)`
  (C++) / `_rigor_field` (Python).
- `canonical_rigor` tracking for `Dipole`: the bend body of `H = delta - (1 + h x) P + h x + h^2 x^2 / 2` is solved
  in closed form (a circle in the bend plane intersected with the exit plane; the vertical motion and the path length
  follow from the turning angle), so a pure dipole is exact for any step with the symplectic methods. The
  quadrupole component enters as thin kicks. The Jacobian is the exact derivative of the closed form (forward-mode
  differentiation). Negative angles are handled by mirror symmetry; the edge angles and the tilt are ignored as in
  `canonical2`. The closed form loses accuracy as the curvature goes to zero (about 1e-14 at h = 1e-3 and growing
  as 1/h), which is irrelevant for real bends.
- `canonical2` now honors beta0 when a beam energy is set: the longitudinal phase slip
  `z' = (1 - beta0^2) delta = delta / gamma0^2` (Hamiltonian term `-(beta0^2 - 1) delta^2 / 2`) is added in the
  `Element` dispatch for every leaf (maps, transfer matrices, and their arrays; `Element.phase_slip`). It is zero when
  the energy is unset, so existing results without an energy are unchanged. Tracking with a beam energy not larger than
  the electron rest energy now raises; the Ring tests use a realistic 6 GeV instead of the dummy 1 eV.

### Changed

- **The default tracking method is now `canonical_rigor`** (exact Hamiltonian, numerically integrated); set
  `tracking_method = 'canonical2'` to get the strict second-order closed-form maps of the development builds before this release. The
  numerical maps converge to the exact ones as `ds` shrinks and need a shorter `ds` than the closed forms for strong quadrupoles.
  The CI suites and parity notebooks that check closed-form maps pin `canonical2` through `canonical2_backend()` in
  `tests/_ci_helpers.py`; the quadrupole CLI prints the `canonical2` map.
- `Ring.update` takes the closed-orbit dispersion from the delta column of the one-turn matrix it already computed
  instead of tracking the dispersion through the ring a second time (-0.5 ms of 12 ms on SPring-8-II), and the
  composite `dispersion_array` computes a leaf's transfer-matrix array once instead of twice (about 13% faster).
  Results are unchanged (1e-15).

- Linear magnets (quadrupole, dipole, and the linear step of nonlinear multipoles) no longer allocate per call and
  evaluate the basis functions C, S and T of `x'' = -K x` in closed form with sinc (`1 - C = 2 sin^2(theta / 2)`)
  instead of a fixed 20-term Taylor series. W is computed only when the path length depends on delta, with a short
  series for `|K s^2| < 1`. On SPring-8-II `transfer_matrix` takes 1.3 ms per turn instead of 2.3 ms; results agree
  with exact rational series to about 1e-15, and one-turn matrices differ from the previous version by about 1e-12
  through rounding.
- `NonlinearMultipole::transfer_matrix` and `map_vector` step through the element without storing every intermediate
  matrix or vector. On SPring-8-II `transfer_matrix` takes 1.1 ms per turn instead of 1.3 ms.

### Fixed

- `transfer_matrix`, `transfer_matrix_array` and `transfer_matrix_from_s` now include the element's own longitudinal
  offset `ds` (`D(-ds) M D(ds)`), so they equal the tracking Jacobian for leaf elements and composites in both
  backends. `NonlinearMultipole` used to apply `ds`, `dx` and `dy` itself while the tracking path already had, so the
  offsets were applied twice when an envelope or a dispersion was propagated through an offset sextupole or octupole.
  Leaf classes now implement the element-frame hooks `local_transfer_matrix(_array)` (Python:
  `_local_transfer_matrix(_array)`); the public methods in `Element` map the parent-frame coordinate into the element
  frame and add the offset drifts. Custom leaf subclasses that overrode `transfer_matrix(_array)` for propagation
  should override the hooks instead.
- Pure tracking (`transfer`, `transfer_array` without an envelope or dispersion) no longer computes the transfer
  matrix of every leaf element. The generic leaf propagation of the 0.4.0 development builds always evaluated the Jacobian, which made
  tracking through nonlinear multipoles about 7x slower for `transfer` and 1.7x for `transfer_array` than v0.3.3;
  `transfer_array` is back to the v0.3.3 speed on SPring-8-II (6.2 vs 6.6 ms per turn), `transfer` is about 2x slower.
- cppegret `EnvelopeArray::from_s` used a strict range check, unlike pyegret and the other arrays, so a position a
  rounding error beyond the end of `s_array` (for example `ring.length` against the accumulated end of
  `transfer_array`) raised `out_of_range`. It now uses the shared `BaseArray::S_TOLERANCE` (1e-6 m).
- pyegret `Element.transfer_matrix` and `transfer_matrix_array` (composite elements, lattices and rings) advanced the
  coordinate with the default integration method and step instead of the requested `method` and `ds`, and
  `transfer_matrix_array` accumulated the matrix with the default method. Jacobians were therefore evaluated along
  the symplectic4 trajectory, so pyegret and cppegret one-turn matrices differed by O(1) for `midpoint`, `rk4`,
  `symplectic1` and `symplectic2` (present since v0.3.3). They now agree to 1e-13. Added
  `tests/test_transfer_matrix_method_ci.py`.
- `NonlinearMultipole`, `Sextupole`, `Octupole` (pyegret and cppegret): `transfer_matrix` and `transfer_matrix_array`
  now evaluate the Jacobian at the offset-corrected point (`ds`, `dx`, `dy` applied to the lab-frame coordinate). The
  development-build leaf implementation ignored the alignment offsets there, so the one-turn matrix of a ring with an offset
  sextupole lacked the feed-down quadrupole (the map itself was correct). Matches v0.3.3 to 1e-16.
- `Ring.update()` (pyegret and cppegret): the closed-orbit search now ends with Newton iterations on the transverse
  one-turn map. The Nelder-Mead stopping point depended on the simplex history, so the two backends differed by about
  1e-12 in `cood0`; with strong sextupoles this was amplified to about 2e-9 in the periodic dispersion. Added
  `tests/test_ring_closed_orbit_ci.py`.

### Changed

- **Breaking (pyegret and cppegret):** the integration method is now a property of each element instead of a
  per-call argument. Every `method` parameter was removed (`transfer`, `transfer_array`, `transfer_matrix(_array)`,
  `map_vector(_array)`, `dispersion(_array)`, `radiation_integrals`, `*_from_s`, `Ring.update`,
  `Ring.find_initial_coordinate_of_closed_orbit`). Use `element.integration_method = 'rk4'` or
  `element.set_integration_method('rk4')` (`Element::set_integration_method` in C++); on a `Lattice` or `Ring` it is
  applied to every descendant. The default is `symplectic4`, and `clone()`/`copy()`/`partial_element_from_s()` keep
  the method. Cached `Ring` quantities are not recomputed when the method changes; call `Ring.update()` again.
  Migration: `ring.update(0., 0.1, 'rk4')` becomes `ring.set_integration_method('rk4'); ring.update(0., 0.1)`.
  Also in this release, `Ring.update` and `find_initial_coordinate_of_closed_orbit` of pyegret take `ds` like
  cppegret, and use it for the closed-orbit search, the one-turn matrix, the dispersion and the radiation integrals.
- `Ring.update()` (pyegret and cppegret) now starts the closed-orbit search from the previous closed orbit.
  `find_initial_coordinate_of_closed_orbit` first tries Newton iterations from the guess and only falls back to the
  Nelder-Mead search if they do not converge. On the SPring-8-II ring the pyegret closed-orbit search drops from about
  32 s to about 3 s per repeated `update()`.

### Changed (breaking)

- `Coordinate`, `CoordinateArray`, `Dispersion` and `DispersionArray` now hold canonical 6D vectors
  `[x, px, y, py, z, delta]` (6xN for arrays). `z` and `delta` are no longer separate constructor arguments.
  `delta = (E - E0)/(c P0)` and `z = s - c t` (ultra-relativistic, `beta0 = 1`).
- `Coordinate.xp` / `yp` (and the array equivalents) are derived as `px/(1+delta)` and `py/(1+delta)`; their setters
  store `px`/`py` using the current `delta`. `Dispersion` exposes `x, px, y, py, z, delta`.
- `Element`, `Drift`, `Steering`, `Quadrupole` and `Dipole` track canonical 6D vectors. `transfer_matrix` is the 6x6
  Jacobian of the nonlinear map at `cood0`; leaf elements implement the new `map_vector` / `map_vector_array` API.
  `Envelope` stays transverse (4x4) and receives the `[:4, :4]` block.
- The `canonical2` tracking Hamiltonian is the **strict second-order expansion** in all six variables (`beta0 = 1`
  unless a beam energy is set):
  `H = (px^2 + py^2)/2 + element terms`, with the dipole `H = ... + (k1 + h^2) x^2/2 - k1 y^2/2 - h delta x`. Consequently
  the `canonical2` optics has no natural chromaticity, which appears with `canonical_rigor` (maps do not depend on `delta`), `Drift` and `Quadrupole` leave `z` unchanged, and
  `dz/ds = dH/d(delta) = -h x` in a dipole (`R56 = -(L - rho sin(angle))` for a sector bend). The transverse maps equal
  the v0.3.3 maps at `delta = 0`; v0.3.3 chromatic terms (`k1/(1 + delta)`, `rho (1 + delta)`) are intentionally dropped.
- `Quadrupole` and `Dipole` use one exact map per transverse plane (`linear_magnet_util` in Python and C++) with closed-form
  basis functions. Dispersion is the exact momentum derivative of the canonical map, with `eta_z` in place of the old
  geometric slope: `eta_px = eta_x' + px` at `delta = 0`.
- The static C++ helpers `Quadrupole::transfer_matrix(length, k1, rmat)`, `Quadrupole::rotation_matrix(tilt)`,
  `Quadrupole::transfer(...)` and `Quadrupole::dispersion(...)` (Python: `Quadrupole.transfer_matrix_from_length_k1`,
  `rotation_matrix(tilt)`, `transfer_by_length_k1`) are removed. Use an element instance and `transfer_matrix` /
  `map_vector`, or `egret::util::rotation6(tilt)`.
- `NonlinearMultipole`, `Sextupole` and `Octupole` integrate the canonical map with the same five methods
  (`midpoint`, `rk4`, `symplectic1/2/4`). Each step uses an exact thick-quadrupole sub-map (`linear_step`) or a
  kick-drift composition; `get_k` returns the local `(k0, k1)` with `dpx + j dpy = -k0 - k1 (x - j y)` per unit length and
  no `1/(1 + delta)` factor. The force does not depend on `delta`, so `z` and `delta` pass through and the additive
  dispersion is zero. The per-method `transfer_matrix_by_*_method` / `transfer_by_*_method` (geometric 4D) are replaced by
  `step_by_*_method(vec0, ds, tmatflag)` / `step_by_*_method(vec0, ds, tmat_flag)` returning `(tmat, vec)`; results equal
  v0.3.3 at `delta = 0` to round-off.
- `Ring.update(delta)` searches the closed orbit over `[x, px, y, py]` at fixed `delta` (Python Nelder-Mead and C++ GSL)
  and returns a 6D `cood0` with `z = 0`. `disp0` is the periodic transverse dispersion; `eta_z` is not periodic and is
  set to zero, as is the delta component. With no chromaticity, tunes and the off-momentum orbit `eta * delta` follow
  directly from the 6x6 one-turn matrix. Python prints are replaced by `logging`. Results equal v0.3.3 at `delta = 0`
  (tunes, radiation integrals, partition numbers).
- `Element::transfer_matrix_array` of a composite element in C++ now multiplies each sub-element matrix by the accumulated
  upstream matrix, and its endpoint is stored at the last index (both were wrong before).
- Fix `Envelope::transfer` (C++): intermediates were lazy Eigen expressions evaluated after `T` and `tau` were overwritten,
  so the U-mode and phase advance of coupled optics differed from the Python backend.
- Fix the eigenmode reconstruction of `Envelope` and `EnvelopeArray` (Python and C++): the modes were scaled by
  `sqrt(chi)` instead of `chi = 1/(2 tau^2 - 1)`, so `Envelope.copy()` and the constructor changed the mode emittances
  of coupled envelopes. `Envelope.estimate_T` (T from the covariance alone) is still only approximate for strong coupling.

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
