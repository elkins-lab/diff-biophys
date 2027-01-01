# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Fixed
- **Tutorial notebooks**: several claimed results that they did not reach. All seven now compare their result with the known answer:
  - 01 runs until the fit has converged.
  - 02 shows one starting point from which gradients find the helix, and one from which they fail.
  - 03 no longer interprets the experimental CD spectra. It checks the gradients instead.
  - 04 and 05 use local data to get close to the target before the refinement.
  - `diff_biophys_showcase` fits a measured SAXS curve of lysozyme.
  - `structure_refinement` shows what the Fourier shell correlation does not see.
- Karplus coefficients 6.98, −1.38 and 1.72 Hz are now credited to Wang & Bax (1996), not Vuister & Bax (1993).

### Added
- A weekly CI run of all tutorial notebooks that checks their results.

## [0.4.0] - 2027-01-01

Results do not change unless you use the new arguments.

### Added
- **SAXS hydration shell**: give `debye_saxs` the `radii` of the atoms (`diff_biophys.saxs.RADII`) to add it. `shell_density` sets its density and can be fitted.
- **SAXS volume scale**: `volume_scale` in `debye_saxs` multiplies all `volumes`, and can be fitted.
- **`accessible_area`**: differentiable solvent-accessible surface area of each atom.
- **SAXS validation**: `debye_saxs` compared with FoXS and with measured data of six proteins (`docs/validation.md`, `benchmarks/SAXS`). With a fitted shell and volume scale, its fits are close to those of FoXS.

### Changed
- `debye_saxs` also accepts NumPy arrays for `q_values` and `form_factors`.

## [0.3.1] - 2026-12-31

Cα shift predictions change only for residues with φ or ψ near ±180°.

### Fixed
- **Cα shifts** (`predict_ca_shifts`, `make_ca_shift_loss`) treat angles as periodic. Residues with φ or ψ just past ±180° used to lose their β-sheet offset, and the prediction jumped there.
- **GmR58A benchmark** uses `nh_bond_vectors` for the N–H bonds. It used the CA→N direction, which gave starting Q-factors of about 0.9 for a structure that fits the data well.
- **Docs**: the rhombicity in `calculate_rdc` is `R = (2/3)(Axx − Ayy)/Azz`. The theory page now describes the ring-current and SAXS solvent models that are implemented.

## [0.3.0] - 2026-12-31

**Results change in this release, and some input is now refused.** When upgrading:
- Redo any SAXS fit that used `volumes`, and any calculation with ring-current shifts.
- If you scaled ring-current `intensity` to ppm yourself, pass `b_factor=1.0`. For carbons, pass `b_factor=2.0`.
- Divide Saupe tensors saved from `make_rdc_refinement_fns` with the default `d_max` by 1,000.
- Remove or rebuild residues with missing backbone atoms before calling `get_backbone_coords`.
- Pass `chain_id` when a structure has several chains.

### Fixed
- **SAXS excluded volume**: the Gaussian now decays as `exp(-q² V^(2/3) / 4π)` (Fraser et al. 1978). It previously used the radius of a sphere of volume V, so it decayed 2.6 times too slowly.
- **SAXS `VOLUMES`**: N, O and P are now 2.49, 9.13 and 5.73 Å³ (were 14.0, 12.0 and 24.4).
- **Ring-current shifts** are now in ppm, 11 times larger than before for protons, matching `synth-nmr`. `calculate_ring_current_shift` takes a new `b_factor` argument (default 11.0 ppm·Å³ for protons; use 2.0 for carbons).
- **`make_rdc_refinement_fns`**: the default `d_max` is now 21,700 Hz (was 21.7), so fitted Saupe tensors are 1,000 times smaller. Q-factors do not change.
- **Structures with several chains**: `get_backbone_coords` no longer interleaves chains that share residue numbers. `get_backbone_coords` and `get_residue_info` keep each chain together, take a new `chain_id` argument, and return matching residues.
- **Backbone extraction** ignores calcium ions (also named `CA`) and ligands. A residue with a missing or duplicate backbone atom now raises a `ValueError`; it used to shift every later atom.
- **`make_rdc_refinement_fns` and `make_ca_shift_loss`** raise a `ValueError` for duplicate residue IDs, which used to match data to the last chain.
- **NaN gradients**: gradients are now finite for `calculate_q_factor` and the Cα shift loss at a perfect fit, for `kabsch_alignment` with symmetric or collinear points, and for `compute_fsc` with empty shells.
- **`compute_fsc`** no longer returns 0 for maps with very large values, which overflowed float32.
- **`jax_to_torch`** no longer fails on `.sum().backward()`, `.mean()` or non-contiguous inputs.

### Changed
- `simulate_cd_matrix` is now marked experimental and issues a `UserWarning`: its spectra are not physically meaningful yet.

### Added
- `D_MAX_NH`, `RING_B_FACTOR_H` and `RING_B_FACTOR_C` in `diff_biophys.nmr.constants`.

## [0.2.2] - 2026-12-31

### Fixed
- On Python 3.14, NumPy 2.3.2 or later is now required. Older versions do not support Python 3.14 and can silently overwrite arrays that are still in use, giving wrong results ([numpy/numpy#28681](https://github.com/numpy/numpy/issues/28681)).

### Changed
- CI no longer tests NumPy 2.2.6 on Python 3.14, a combination NumPy does not support.

## [0.2.1] - 2026-06-30

### Changed
- **Test Infrastructure**: Enabled parallel testing via `pytest-xdist`, isolated slow interactive notebook tests with `@pytest.mark.slow`, and correctly configured the JAX compilation cache.
- **Linting & Typing**: Fixed minor docstring formatting issues in `diff_biophys/nmr/chemical_shifts.py` for MkDocs strict builds, and resolved `mypy` typing errors for `tests/` and `examples/` directories.

## [0.2.0] - 2026-06-17

### Added
- **Benchmarking Suite**: Validated `diff-biophys` against experimental NMR data for proteins 2KZV and GmR58A (Li et al. 2023).
- **Refinement Factories**: New high-level APIs `make_rdc_refinement_fns` and `make_ca_shift_loss` to simplify experimental data integration.
- **Robust Backbone I/O**: Direct support for loading PDB models and extracting N–CA–C coordinates into JAX arrays via `biotite`.
- **Edge Case Test Suite**: Comprehensive tests for numerical singularities (CD), collinearity (Kabsch), and empty input handling.

### Fixed
- **RDC Overfitting**: Implemented fixed-tensor refinement (periodically updated) to prevent trivial Q-factor minimization.
- **NH Bond Reconstruction**: Improved peptide-plane bisector method for more accurate NH vector orientations from backbone coordinates.
- **Test Coverage**: Achieved 100% coverage across all core biophysical modules.

## [0.1.6] - 2026-06-14

### Fixed
- Fixed syntax error in `examples/interactive_tutorials/03_cd_spectroscopy.ipynb`:
  a stray backslash continuation in the notebook generator fused the docstring
  of `cd_at_222nm` with its first statement, causing a `SyntaxError` in Colab.
  Fixed in both the notebook and the generator source.

### Added
- **Regression test suite for four scientific-review findings** (Issues 1–4):
  - *Issue 1 (NeRF geometry):* `test_nerf_dihedral_roundtrip` (parametrized
    over 13 angles, verifies `position_atom_3d → compute_dihedrals` roundtrip
    to < 0.01°) and `test_nerf_alpha_helix_is_right_handed` (cross-product
    handedness check on ideal α-helix chain).
  - *Issue 2 (Karplus offset):* `test_karplus_requires_phi_offset_not_raw_phi`
    quantifies the > 1 Hz error from passing raw φ instead of θ = φ − 60°.
  - *Issue 3 (chemical shift cap):* `test_ca_shift_max_helix_offset_is_half_of_offset_helix`
    pins the 50% effective-weight cap that is intrinsic to the softmax coil prior.
  - *Issue 4 (SAXS excluded volume):* `tests/test_saxs_excluded_volume_fraser.py`
    validates the Fraser (1978) 4π Gaussian denominator via q → 0 limit,
    q → ∞ limit, 1/e decay point, and linear ln(EV) vs q² slope test.
- Expanded `calculate_karplus_j` docstring with an `.. important::` block
  documenting the mandatory θ = φ − 60° offset for ³J(HN,Hα).
- Added inline `NOTE` comment in `chemical_shifts.py` explaining the 50%
  maximum helical weight and how to compensate for quantitative SPARTA+ parity.

### Removed
- Removed `examples/interactive_tutorials/generate_notebooks.py` from version
  control (added to `.gitignore`). The `.ipynb` files are the primary source;
  keeping both caused two-source-of-truth drift (the notebook syntax error
  originated from a bug in the generator).

## [0.1.5] - 2026-06-12

### Added
- **Differentiable Radius of Gyration (Rg) kernel** (`diff_biophys.saxs.rg`):
  fully differentiable Rg calculation, compatible with JAX `grad` and `vmap`.
- **Differentiable `Ensemble` class** (`diff_biophys.ensemble`): population-weighted
  ensemble averaging now supports `jax.grad` end-to-end, enabling ensemble
  refinement against experimental observables.
- **Comprehensive autodiff and geometry test suites**: new tests covering
  autodifferentiation through all kernels, geometry round-trips, and end-to-end
  gradient-descent refinement scenarios.
- **SAXS topology and RDC physics validation tests** for scientific correctness.
- **Three undergraduate interactive tutorials** (Jupyter notebooks):
  `01_hello_gradient_descent`, `02_nmr_fundamentals`, `03_cd_spectroscopy`;
  all configured for one-click launch on Google Colab.
- **Comprehensive documentation overhaul**: expanded `theory.md` (~950 lines),
  `use_cases.md` (~550 lines), `concepts.md` (~290 lines); new API reference
  pages for geometry, NMR, CD/cryo-EM, and SAXS modules.
- OpenSSF Best Practices badge and associated documentation.

### Fixed
- Corrected documentation URLs to the `elkins-lab` GitHub organization.
- Fixed `codecov-action` v5 syntax (`file` → `files`) in CI workflow.
- Pinned GitHub Actions to Node.js 24 to resolve deprecation warnings.
- Kernel numerical stability improvements in `ensemble.py` and `rdc.py`.

## [0.1.4] - 2026-06-11

### Added
- Comprehensive property-based testing using `hypothesis` to verify Kabsch alignment and NeRF kinematics geometry.
- New numerical stability checks testing edge cases (e.g. `sinc` limits in Debye scattering and overlaps in CD matrix method).
- Added `hypothesis` to `pyproject.toml` `dev` optional-dependencies.
- Added an Interdisciplinary "Concepts & Context" guide to documentation to clarify jargon for ML researchers and biologists.

### Fixed
- Fixed notebook integrity test relying on strict directory structure by recursively globbing for notebooks (`rglob`).
- RDC Q-factor edge case when experimental data is strictly zero.

## [0.1.3] - 2026-06-07

### Security
- Removed compromised `polyfill.io` CDN script from MkDocs configuration to resolve supply-chain vulnerability.
