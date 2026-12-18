# Changelog

All notable changes to Astropop are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and version tags track the [GitHub releases](https://github.com/sparc4-dev/astropop/releases).

## [Unreleased]

### Added

- Optional threaded FITS header scanning in `FitsFileGroup` through `workers`,
  preserving input order, failed-file handling and cached-table ownership.
- Configurable optional `FrameData` uncertainty and flag storage on `AstropopConfig`
  (`FRAMEDATA_DISABLE_UNCERTAINTY` and `FRAMEDATA_DISABLE_FLAGS`).
- Bounded working-memory chunk planning (`memory_limit` and `use_disk_cache`)
  and explicit validity masks in `imcombine`.
- Integer data and uncertainty storage support in `FrameData` and `imcombine`.
- Exposed astroquery `find_mirror` support for SIMBAD and VizieR catalog queries.
- Comprehensive canonical module guides, task/diagnostic tutorials with generated
  Jupyter notebook downloads, Mermaid architecture diagrams, type-annotation
  documentation checks, and Sphinx nitpicky doctest/HTML validation.

### Changed

- Stream primary FITS headers during `FitsFileGroup` scans without seeking
  through compressed image data; recognize `.xz` files in directory scans.
- Replaced the `FitsFileGroup` SQLite backend with plain Astropy tables and
  optional ECSV persistence through `cache_table`. This replaces `database`;
  existing SQLite indexes must be rebuilt from the FITS headers. Removed the
  `dbastable` dependency.
- Raised minimum supported versions to Python >= 3.11, `astropy>=7.0`,
  `numpy>=2.0`, `scipy>=1.13`, `astroquery>=0.4.12`, and `photutils>=3.0`.
- Migrated `photometry` source measurements to `photutils>=3.0` APIs and
  `catalogs` Gaia DR3 queries from ESA TAP to VizieR (`I/355/gaiadr3`).
- Separated offline mocked catalog tests (`tests/test_catalogs_online.py`) from
  bounded live server conformance checks (`tests/test_catalogs_online_conformance.py`),
  skipping live conformance checks when remote servers fail to connect.
- Unified image arithmetic through `ImArith` with optional error propagation and
  exclusion of rejected samples from summed uncertainties.
- Relocated Quality flags documentation into the `FrameData` module guide and
  expanded introductory guides across `FrameData`, `Catalogs`, and `FitsFileGroup`.

### Fixed

- `math`: corrected uncertainty propagation at singularities and exact powers,
  QFloat validation, copying, formatting, unit conversion, NumPy dispatch,
  squared uncertainties and NaN-aware reduction sample counts.
- `math`: clipped off-image cutouts without negative-index wrapping, included
  all array elements in short hashes, and validated hash lengths.
- `math`: excluded singular PSF fit bounds, added analytical model derivatives,
  and preserved individual Gaussian FWHMs in model sets.
- `framedata`: preserved uncertainty assignment dtypes, separated multiline FITS
  `HISTORY`/`COMMENT` cards, fixed protected-header stripping, checked uncertainty
  units on float frames, compared units by value, closed memmap files before
  deletion, initialized `TempFile.file`, and fixed cache-cleanup iteration.
- `image`: fixed non-square dimension slicing in registration clipping, kept
  optional arrays across trimming and registration, and cleared stale WCS headers
  in `imarith`.
- `file_collection`: avoided mutating the FITS extension list when adding
  compression suffixes.
- `astrometry`: replaced undeclared `six` usage with builtin `str` checks and
  fixed Windows temporary-file handling in offline `solve-field` execution.
- `py_utils`: handled nested event loops cleanly when running asynchronous
  subprocesses synchronously.
- `math`: fixed `propagate_2` NaN fallback behavior.

## [0.9.4] - 2024-06-20

### Changed

- Updated `astrometry` solver handling and tests for newer `solve-field` APIs.
- Updated CI workflows to test Python 3.13, enforce `ruff` linting, and separate
  devdeps/cross-platform jobs.

### Fixed

- Updated NumPy 2.0 compatibility across array and `QFloat` operations and removed
  deprecated NumPy functions.
- Fixed `skimage` `phase_cross_correlation` `return_error` handling in
  `image.register`.
- Resolved `Gaia` space-motion coordinate query handling and `GSC2.2` catalog
  tests.

## [0.9.3] - 2023-09-27

### Added

- Added `dbastable` SQL backend support for `FitsFileGroup` and `imcombine`,
  exposing `FitsFileGroup.keys` and `list_fits_files`.
- Added `QFloat` statistical functions and `copysign`, plus expanded coverage
  across `photometry`, `image.processing`, `file_collection`, and `math.physical`.

### Changed

- Migrated packaging configuration from `setup.cfg` to `pyproject.toml`.
- Reworked `FrameData` cache management and protected meta/header handling.
- Improved `daofind` background subtraction and morphology performance.

### Deprecated

- Deprecated `sepfind` in `astropop.photometry.detection`.

### Removed

- Removed legacy `astropop.image.reproject`, `_astropy_init.py`, `process_list`,
  `check_iterable`, and `IndexedDict`.

### Fixed

- Prevented VizieR unclosed-file warnings and handled `None`/missing SIMBAD
  object queries cleanly.
- Fixed `photutils` deprecation warnings in aperture photometry tests and `solve-field`
  config file creation in `astrometry`.

## [0.9.2] - 2023-09-12

### Fixed

- Fixed header merging (`only_equal` comments preservation and `imarith` header
  propagation) and refactored `FrameData` meta normalization.
- Fixed quarter-wave `k` determination and polarimetry fitting edge cases.
- Avoided mutating input image arrays during background estimation, detection, and
  aperture photometry.

## [0.9.1] - 2023-09-05

### Fixed

- Issued a `UserWarning` instead of raising an error on duplicate FITS header
  keywords and handled `None` history/comment values in `to_hdu()`.
- Properly mapped Gaia photometric variability flag types.
- Ignored FITS verification warnings when writing `astrometry.net` `.xyls` tables.

## [0.9.0] - 2023-06-27

### Added

- Refactored `catalogs` API exposing `SourcesCatalog` separately from online
  catalog backends (`vizier`, `simbad`, `gaia`, including UCAC4 support).
- Added FITS header key casefolding utilities and `FrameData` `add_flags`, `write`,
  and memory-map copy support.
- Added source `flags` tracking in `aperture_photometry`.

### Changed

- Dropped deprecated/broken `solve_photometry`.
- Updated `math.models` Gaussian and Moffat implementations.

## [0.5.4] - 2022-08-14

### Added

- Refactored dual-beam `polarimetry` models and Stokes fitting classes (half-wave
  and quarter-wave retarders, SLS fitting, Quantity `theta` output).
- Added `QFloat` `hypot`, `arctan2`, exponential/logarithmic ufuncs, and `mean`/`sum`
  array functions.

### Changed

- Updated `scipy` usage and minimum supported version.
- Made `register` `skip_failure` handling safer for image lists and preserved
  memmap state when not operating in place.

## [0.5.3] - 2022-04-28

### Added

- SQLite database backend for `FitsFileGroup`, supporting recursive glob matching,
  `relative_path`, and `full_path` helpers.
- Added `FrameMeta` metadata container for `FrameData` and `gnomonic_tangential_projection`
  in `astropop.math`.

### Removed

- Removed `CaseInsensitiveDict` and legacy `db_api`.

## [0.5.2] - 2022-02-12

### Changed

- Experimental `0.5.x` releases refactoring `image.register`, `FitsFileGroup`
  SQL selection, `SIMBAD` catalog queries, `sep` byte-order handling in detection,
  and `FrameData` uncertainty getters (`0.5.0`, `0.5.1`, and `0.5.2` released
  together on 2022-02-12).

## [0.3.0] - 2019-04-01

### Added

- Early development release supporting Polima2 reduction and initial Astropop
  pipeline modules.

[Unreleased]: https://github.com/sparc4-dev/astropop/compare/0.9.4...HEAD
[0.9.4]: https://github.com/sparc4-dev/astropop/compare/0.9.3...0.9.4
[0.9.3]: https://github.com/sparc4-dev/astropop/compare/0.9.2...0.9.3
[0.9.2]: https://github.com/sparc4-dev/astropop/compare/0.9.1...0.9.2
[0.9.1]: https://github.com/sparc4-dev/astropop/compare/0.9.0...0.9.1
[0.9.0]: https://github.com/sparc4-dev/astropop/compare/0.5.4...0.9.0
[0.5.4]: https://github.com/sparc4-dev/astropop/compare/0.5.3...0.5.4
[0.5.3]: https://github.com/sparc4-dev/astropop/compare/0.5.2...0.5.3
[0.5.2]: https://github.com/sparc4-dev/astropop/compare/0.3.0...0.5.2
[0.3.0]: https://github.com/sparc4-dev/astropop/releases/tag/0.3.0
