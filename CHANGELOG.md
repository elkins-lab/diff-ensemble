# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- `load_saxs(path, *, q_unit)` reads an experimental SAXS profile and returns `(q, intensity, sigma)`. `q_unit` is required (`"1/A"` or `"1/nm"`), and q is returned in 1/Angstrom. `sigma` is `None` when the file has no error column.

## [0.2.0] - 2027-01-01

This is a minor-version bump rather than a patch because two changes alter
results for existing users. Both are corrections of genuine errors, not
changes of direction, but neither is a safe drop-in upgrade.

### Breaking
- **Generated structures differ from 0.1.x.** The backbone torsion-to-atom
  assignment was wrong, so every structure built by `build_backbone_coords` has
  changed. Existing checkpoints still load, but produce different coordinates;
  any result derived from 0.1.x geometry should be regenerated. Details under
  *Fixed* below.
- **`compute_rg` and `compute_end_to_end_distance` return different values.**
  They now report `sqrt(<X^2>)` rather than `<X>`, which is the quantity SAXS and
  polymer theory actually define. The two coincide only for a rigid ensemble and
  diverge as the ensemble broadens, so reported statistics change for exactly the
  disordered ensembles this package targets. The per-model arrays are unchanged:
  `rg_per_model.mean()` recovers the old number.

### Fixed
- **Backbone geometry (breaking change to generated structures).** `build_backbone_coords`
  assigned each torsion to the wrong bond: the per-residue dihedrals were interleaved as
  `(ω, φ, ψ)` and offset by one atom, so ω (fixed at π) was applied where ψ belonged, φ where
  ω belonged, and ψ where φ belonged. Structures were therefore built with a non-planar
  peptide bond and permuted φ/ψ, and coordinates did not correspond to the torsions the VAE
  predicted. Dihedrals are now assigned as `(ψ_i, ω_i, φ_{i+1})` per IUPAC convention.
  Asking for an α-helix now yields an α-helix. Any saved checkpoint will produce different
  (and different-sized) ensembles than before.
- The first residue's seed coordinates used a 1.317 Å Cα–C bond and a 114.3° ∠(N, Cα, C),
  instead of the idealised 1.525 Å and 111.2° used for every other residue. Residue 0 is now
  placed analytically from the same geometry constants as the rest of the chain.
- **`EnsemblePredictor.compute_rg` now returns the root-mean-square radius of gyration,
  sqrt(<Rg²>), instead of the mean of the per-model Rg.** sqrt(<Rg²>) is what a scattering
  experiment reports: the ensemble intensity is the population-weighted sum of the
  per-conformer intensities and the Guinier expansion is linear in Rg², so a Guinier fit
  recovers the mean *square*. The two differ by the conformational spread (Jensen's
  inequality), so the gap is widest for exactly the disordered ensembles this package
  targets. The per-model array is still returned, so `rg_per_model.mean()` recovers the old
  value. The validation helpers and the README figure use the same definition.
- **`EnsemblePredictor.compute_end_to_end_distance` likewise returns sqrt(<R_ee²>)** rather
  than the mean of the per-model distances. Polymer theory is written in terms of the mean
  square: an ideal chain obeys <R_ee²> = N b² and <R_ee²> = 6<Rg²>, and Flory scaling is
  defined on sqrt(<R_ee²>). The per-model array is still returned.
- `save_ensemble_to_pdb` failed `mypy` under NumPy 2.2.6 stubs: `np.asarray` narrows the
  parameter to a precise shape type that those stubs reject when assigned to Biotite's
  `coord` attribute. The conversion now binds a separately annotated local.
- `build_backbone_coords` raises a clear `ValueError` for `seq_len < 2` instead of failing
  with an `IndexError` from inside the NeRF kernel.
- `save_ensemble_to_pdb` now raises `ValueError` for a non-3-D coordinate array or an atom
  count that is not a multiple of 3. Previously such input was silently truncated to whole
  residues and then failed inside Biotite with an unrelated error, or wrote a corrupt file.
  Its type annotation now reflects that it accepts JAX arrays as well as NumPy arrays.
- `save_ensemble_to_pdb` no longer prints to stdout.
- Corrected the GitHub organisation in the `NotImplementedError` messages for the NMR
  observables, and in the "Open in Colab" links (`elkins` → `elkins-lab`); both pointed at a
  non-existent repository.
- The README quick-start example referenced `params` before defining it and could not run as
  written.
- On Python 3.14, NumPy 2.3.2 or later is now required. Older versions do not support Python 3.14 and can silently overwrite arrays that are still in use, giving wrong results ([numpy/numpy#28681](https://github.com/numpy/numpy/issues/28681)).

### Documentation
- Docstrings now use Markdown rather than reStructuredText roles. The API reference
  rendered 41 `:class:` / `:func:` / `:meth:` / `:math:` roles as literal text, including
  every mathematical expression, because mkdocstrings' Python handler does not interpret
  Sphinx roles. Cross-references are now mkdocstrings identifiers that render as working
  links, math uses `$...$` and renders through the already-configured arithmatex/MathJax
  pipeline, `.. note::` directives are Material admonitions, and the `EnsemblePredictor`
  example is a fenced code block (with the missing `jax.numpy` import added, so it runs
  as written).

### Added
- `load_ensemble_from_pdb` reads backbone-only PDB ensembles written by
  `save_ensemble_to_pdb`.
- **Residual dipolar couplings are now implemented.** `diff_biophys.nmr` shipped in 0.4.0,
  so `get_ensemble_rdc` no longer raises `NotImplementedError`. It computes RDCs for bonds
  given as atom-index pairs; the new `get_ensemble_amide_rdc` reconstructs amide N-H vectors
  from the N-CA-C backbone, which cannot be addressed by index pair because the backbone
  holds no hydrogens. Both average the *per-conformer* RDCs: the projection onto the Saupe
  tensor is quadratic in the bond vector, so the RDC of a mean structure is not the
  ensemble-averaged RDC, and for a disordered chain the two differ by more than the signal
  itself. Both accept optional ensemble `weights`.
- `get_ensemble_amide_rdc` returns values for residues 1 onwards: residue 0 has no preceding
  carbonyl, so no amide N-H vector is defined for it (and the N-terminus is NH3+ regardless).
  Upstream silently substitutes a fallback vector for residue 0; this package drops it rather
  than report a non-physical coupling.
- `get_ensemble_rdc` validates its atom indices. JAX clamps out-of-range indices instead of
  raising, so an off-by-one bond table would otherwise have returned a plausible RDC for a
  bond that does not exist.
- `test_rdc_forward_path_runs_on_the_spa_ensemble`, covering the full torsions -> amide RDC
  path on a 120-residue CASP16 T1200 ensemble, including gradient flow.
- Geometry regression tests asserting that φ/ψ measured back out of the generated Cartesian
  coordinates match the torsions that went in, that ω stays *trans*, that bond lengths and
  angles are ideal, and that canonical (φ, ψ) values reproduce the textbook α-helix,
  β-strand and polyproline-II rise per residue. These fail against the previous geometry.
- Real unit tests for the RDC Q-factor metric (zero for perfect agreement, scale invariance,
  monotonicity).
- PyPI classifiers, keywords and `[project.urls]` metadata.
- `CITATION.cff`, so the repository can be cited directly.

### Changed
- The Sic1 and CASP16 T1200 benchmarks are now explicitly `xfail`-marked targets. They
  previously ran against an untrained model and asserted either a range the untrained prior
  happened to fall in, or, for the RDC Q-factor, placeholder data compared against itself —
  which could never fail. The scientific targets are preserved; what is asserted is now only
  what the code actually establishes.
- README: RDC and chemical-shift prediction are marked as planned rather than available, and
  the validation section states what the suite actually demonstrates.
- CI now generates a coverage report, so the Codecov badge reflects real data. Previously
  `pytest` ran without `--cov` and the upload step had nothing to send.
- CI no longer tests NumPy 2.2.6 on Python 3.14, a combination NumPy does not support.
- The CI matrix runs macOS on the oldest and newest supported combinations only, reducing
  the test matrix from 20 jobs to 15. GitHub grants far fewer concurrent macOS runners than
  Linux or Windows, so requesting seven at once left the surplus queued and some were
  cancelled without executing a step. Every NumPy, Python and JAX version is still covered
  on at least two operating systems.
- Every CI job now sets `timeout-minutes` (20 for the test matrix, 15 for docs and publish).
  GitHub's default is 6 hours, so a hung job previously burned wall-clock while reporting
  nothing useful. Note this bounds execution only: queue time is not counted against it.
- The package summary, keywords and README lead paragraph now front-load the terms people
  actually search for (IDP, SAXS, JAX, conformational ensemble) instead of opening with
  framework vocabulary.
- The project is described as targeting **flexible and intrinsically disordered proteins**
  rather than IDPs alone. Nothing in the package is IDP-specific: the decoder is not
  residue-conditioned, and the SAXS and RDC kernels are general. The framing also sat badly
  with the CASP16 T1200 benchmark, which is two ordered SpA domains joined by a flexible
  linker, not an IDP. IDPs remain the primary target and are still named first.
- The CASP16 T1200 RDC benchmark is still `xfail`, but for an accurate reason: it now awaits
  the BMRB 53002 experimental table and a trained model, not a missing kernel.
- README and the docs landing page no longer list RDCs as planned.

## [0.1.3] - 2026-06-30

### Added
- Added `readme` metadata to `pyproject.toml` to correctly render the project description on PyPI.
- Integrated `hypothesis` property-based testing and parameterized core testing for robust shape and dimension contract verification.
- Added explicit shape validation checks to functions in `diff_ensemble/model.py`.
- Added mock PED ensemble parity test for structurally valid verification in the test suite.

### Fixed
- Fixed `Type` syntax error with PyPI `numpy` stubs under Python 3.12 by setting `python_version = "3.12"` in mypy configuration.
- Fixed Biotite `AtomArrayStack` strict numpy dtype type-checking assignment errors in `diff_ensemble/io.py`.

### Documentation
- Updated URLs and badges in `README.md` to point to the correct GitHub actions and PyPI configurations.

## [0.1.2] - 2026-06-07

### Security
- Removed compromised `polyfill.io` CDN script from MkDocs configuration to resolve supply-chain vulnerability.
