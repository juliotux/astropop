Construct a normalized master flat
==================================

Subtract the master bias from each flat, remove exposure-to-exposure changes
in illumination, and combine the normalized responses. A flat is a multiplicative
sensitivity correction, unlike the additive bias.

.. tutorial-notebook:: master_flat

.. tutorial-data::

Use the raw flats and the bias master from :doc:`master_bias`, or its
reference equivalent. This stage writes ``reduced/master_flat.fits``.
See :doc:`../../getting_started/examples` for archive layout, configuration, and rerun policy.
Run from the extracted bundle root when following the HTML examples::

    >>> from pathlib import Path

.. code-block:: pycon

    >>> data = Path('data')  # doctest: +SKIP

.. doctest::
    :hide:

    >>> from tempfile import TemporaryDirectory
    >>> from tutorial_data import generate_dataset

    >>> _temporary = TemporaryDirectory()
    >>> data = Path(_temporary.name).resolve() / 'data'
    >>> generate_dataset(data, include_extras=False)

Read the calibration and normalize each flat
--------------------------------------------

Select flats for the science filter and detector settings using the
:ref:`calibration compatibility rules <calibration-selection>`; the bundle's
filename pattern already selects one group. Check the master bias geometry
and units before subtracting it.

Use your preceding stage's master bias if it is available; otherwise use the
reference product included in the download::

    >>> import numpy as np
    >>> from astropy import units as u
    >>> from astropop.framedata import read_framedata
    >>> from astropop.image import imarith, imcombine
    >>> from astropop.image.processing import subtract_bias

    >>> output = data.parent / 'reduced'
    >>> inputs = output if (output / 'master_bias.fits').exists() else data / 'reference'
    >>> master_bias = read_framedata(inputs / 'master_bias.fits')
    >>> flat_files = sorted((data / 'raw').glob('flat_*.fits'))
    >>> normalized_flats, levels = [], []
    >>> for path in flat_files:
    ...
    ...     # Remove the additive bias before estimating each flat's illumination level.
    ...     corrected = subtract_bias(read_framedata(path), master_bias)
    ...     level = np.median(corrected.data)
    ...     if not np.isfinite(level) or level <= 0:
    ...         raise ValueError('Flat illumination must have a finite positive normalization.')
    ...     levels.append(level)
    ...
    ...     # The ADU denominator makes each normalized flat dimensionless.
    ...     normalized_flats.append(imarith(corrected, level * u.adu, '/'))

    >>> print(f"{'exposure':>8} {'median (ADU)':>12}")
    exposure median (ADU)
    >>> for i, level in enumerate(levels):
    ...     print(f'flat_{i:<3d} {level:12.0f}')
    flat_0           8995
    flat_1           9996
    flat_2          10994
    flat_3          11996
    flat_4           9496
    flat_5          10498

    >>> master_flat = imcombine(normalized_flats, method='median', dtype='float32')

    >>> print(f'Median response: {np.median(master_flat.data):.3f}; units: {master_flat.unit.physical_type}')
    Median response: 1.000; units: dimensionless

Bias subtraction must precede normalization. The median level is appropriate
for these star-free, smoothly illuminated flats. Inspect real flats for stars,
vignetting, shutter structure, and changes in illumination before adopting the
same estimator. Without per-frame normalization, illumination differences can
dominate pixel-to-pixel comparisons between exposures: a median tends to select
the middle illumination levels, while a mean gives brighter exposures more
influence on the estimated response. Normalization puts the exposures on a
common scale for combination and any rejection. The normalized flat is
dimensionless. The measured scalar levels are treated as exact in these
divisions; their estimation uncertainty
and the correlations introduced by normalization are not modeled.

Inspect normalization in a strip crossing the dust shadow
----------------------------------------------------------

A full-height column median can hide a localized dust shadow. Use rows 80–100
of these inputs to inspect the same detector strip in every exposure. Before
normalization the profiles differ mainly in illumination. After normalization,
show their differences from the master in a map with one row per exposure,
rather than placing six almost identical response curves on top of one
another:

.. plot:: _ext/workflow_figures.py plot_flat_normalization
    :include-source: false
    :alt: Profiles through rows 80 to 100 before normalization, followed by a percentage-residual heatmap with one row per normalized exposure and eight-column detector bins. The upper panel shows illumination differences and a dust depression; the lower panel resolves small disagreements around zero.
    :caption: Compare the same detector strip before and after normalization. Upper: bias-subtracted input profiles in ADU; the legend reports each exposure's normalization level. Lower: 100 × (normalized input / master − 1), summarized by the median in 21-row by eight-column tiles. A separate row for each input exposes discrepancies without overlapping curves. Each input contributed to this master, so these residuals are a consistency diagnostic, not an independent accuracy estimate.

A broad slope or localized feature in the residual map calls for
inspecting that exposure's illumination, dust pattern and detector settings.
Random pixel noise alone should not produce a repeatable coherent structure.
These tile medians suppress pixel-scale differences; inspect the full images
and the withheld-exposure check below as well.

.. tip:: **Avoiding high RAM usage with many flats**

    The example above keeps every normalized exposure in ``normalized_flats``.
    For large detector formats or long flat sequences, write each normalized
    flat to a temporary FITS file, release the in-memory frame, and pass the
    file paths to ``imcombine(..., dtype='float32', memory_limit=...,
    use_disk_cache=True)``. Disabling unused optional arrays on
    ``AstropopConfig`` before loading also cuts memory per frame proportionally;
    see :ref:`imcombine-memory-planning`.

Inspect the master at large and small spatial scales
-----------------------------------------------------

The master must retain both the broad response gradient and the dust shadow.
Center the full-map color scale on unity to distinguish lower and higher
response. Then inspect a dust-region cutout after dividing by the master’s
column-median profile; this removes the broad gradient **only for display**.
The master saved for calibration still contains the full response.

.. plot:: _ext/workflow_figures.py plot_flat
    :include-source: false
    :alt: Normalized master response map with a dust-region rectangle, a zoomed percentage-departure map with the broad column gradient divided out, and a histogram of master response values marked at unity.
    :caption: Left: the full master, with unity at the center of the color scale and the cutout outlined. Middle: dust structure near (170, 90), shown as 100 × (master / column median − 1); this diagnostic is not the flat used for correction. Right: response distribution over all pixels. Its width includes real detector structure and is not an estimate of calibration noise.

A response below one causes ``flat_correct`` to increase the science value at
that pixel; a response above one decreases it. The dust shadow therefore
belongs in the correction map. Very small or nonfinite values instead need an
explicit quality policy: normalizing them does not make them usable.

Check a flat that did not contribute to the comparison master
-------------------------------------------------------------

Dividing an input by a master containing that same input understates the
disagreement. As an additional check, leave flat 0 out and build a comparison
master from the other five normalized exposures. Divide flat 0 by that master;
an unchanged response pattern should give a ratio near unity::

    >>> # This five-input master is only for the check; keep the six-input final master.
    >>> validation_master = imcombine(normalized_flats[1:], method='median', dtype='float32')
    >>> validation = imarith(normalized_flats[0], validation_master, '/')
    >>> validation_residual = 100 * (validation.data - 1)

.. plot:: _ext/workflow_figures.py plot_flat_validation
    :include-source: false
    :alt: Percentage residual image of flat 0 divided by a master of the other five exposures, beside the residual histogram with zero marked.
    :caption: Flat 0 was withheld from this comparison master. A symmetric map scale clips the largest one percent of absolute residuals for visibility; the histogram includes every finite residual. Look for a remaining gradient, dust ring, or isolated defects as well as overall scatter. This is a check on the consistency of these flats, not on how well dome illumination represents the sky.

The ratio still contains photon and read noise from both the withheld exposure
and the comparison master. Their common master bias also introduces shared
calibration error, so the residuals are not fully statistically independent.
Inspect each input in turn on observations; one withheld flat cannot establish
stability of a whole night. The six-input ``master_flat`` remains the final
product; this check does not replace it with ``validation_master``.

Save the full response map
--------------------------

Low-response pixels amplify noise during division. A detector-quality policy
must identify unusable regions; normalization does not repair them. The
convenience calibration functions currently clear flags, so restore your chosen
quality map explicitly as described in :doc:`../diagnostics/quality_propagation`::

    >>> output.mkdir(exist_ok=True)
    >>> master_flat.write(output / 'master_flat.fits', overwrite=True)

    >>> print('Saved: master_flat.fits')
    Saved: master_flat.fits

Continue with :doc:`science_reduction`.

.. doctest::
    :hide:

    >>> _temporary.cleanup()
