Version changes and reproducible reductions
============================================

This guide describes the development checkout, not a promise that every
published release has the same API. Check ``astropop.__version__`` and the
installed metadata before migrating a production reduction. Use the
`GitHub releases <https://github.com/sparc4-dev/astropop/releases>`_ and
`commit history <https://github.com/sparc4-dev/astropop/commits/main/>`_ as the
version-qualified record of changes.

Unreleased changes after 0.9.4
------------------------------

The following changes apply after the ``0.9.4`` release:

* Optional arrays are configured through class attributes on ``AstropopConfig``
  (introduced after ``0.9.4``).
  Set ``FRAMEDATA_DISABLE_UNCERTAINTY`` before constructing/loading frames to omit
  stored errors and skip image uncertainty calculation. There is no separate
  arithmetic-only uncertainty switch. Set ``FRAMEDATA_DISABLE_FLAGS`` separately
  when flag/mask storage is unwanted. See :doc:`../modules/utilities/configuration`.
* Combination dtype controls stack/output storage while temporary NumPy
  calculations may promote. Code expecting integer accumulators to wrap should
  instead use the documented numerical contract. See
  :doc:`../modules/image/imcombine`.
* Minimum dependency versions for this branch are listed in
  :doc:`../getting_started/installation` and ``pyproject.toml``. Check the
  metadata of the target release when pinning older versions.

Existing behavior to check when migrating
-----------------------------------------

These contracts also matter when upgrading; they are not all new since 0.9.4:

* Arithmetic does not exclude masked operand values. Combination excludes
  masked samples; calibration convenience functions clear flags; FITS exchange
  retains a Boolean mask rather than every reason bit. See
  :doc:`../tutorials/diagnostics/quality_propagation` for an explicit quality policy.
* Mean/median combination uses scatter errors, while sums can propagate input
  errors. Identical nominal inputs can have zero combined scatter despite
  nonzero measurement errors. See :doc:`../modules/framedata/uncertainties`.

For example, migrate an application-specific “skip arithmetic errors” setting
to a process policy before any input is read:

.. code-block:: pycon

    >>> from astropop.config import AstropopConfig as conf  # doctest: +SKIP
    >>> from astropop.framedata import read_framedata  # doctest: +SKIP

    >>> conf.FRAMEDATA_DISABLE_UNCERTAINTY = True  # doctest: +SKIP

    >>> # Set the allocation policy before loading pixels and their optional arrays.
    >>> frame = read_framedata('science.fits')  # doctest: +SKIP

This static recipe requires your file and deliberately disables all FrameData
image uncertainty calculation. If later stages require errors, use a consistent
enabled policy instead; toggling visibility does not reconstruct lost errors.

Record enough to repeat the result
-----------------------------------

Save the exact package version/commit, Python and dependency versions, detector
unit/gain conventions, optional-array settings, input/calibration identities,
rejection and normalization settings, dtype and memory/cache settings,
registration algorithm/window/reference, photometry apertures/noise model,
coordinate frames/epochs and catalog release/query date. A citation alone does
not identify a reproducible software environment. See :doc:`citation`.
