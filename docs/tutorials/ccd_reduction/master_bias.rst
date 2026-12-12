Construct a master bias
=======================

Combine bias exposures before subtracting the detector's additive offset from
flats or science frames. The structured bias here varies across the detector;
a single scalar subtraction would not remove that structure.

.. tutorial-notebook:: master_bias

.. tutorial-data::

Use the bias exposures in ``data/raw``. This stage writes
``reduced/master_bias.fits``; see :doc:`index` for the dataset assumptions.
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

Select and combine bias exposures
---------------------------------

Follow the :ref:`calibration compatibility rules <calibration-selection>` to
verify exposure type and matching camera settings against the observing log.
This bundle's filenames provide a convenient preselected set::

    >>> import numpy as np
    >>> from astropop.framedata import read_framedata
    >>> from astropop.image import imcombine

    >>> bias_files = sorted((data / 'raw').glob('bias_*.fits'))
    >>> first_bias = read_framedata(bias_files[0])

    >>> # Compare input levels before combining; spatial scatter also includes detector structure.
    >>> print(f"{'input':>5} {'median (ADU)':>12} {'std (ADU)':>9}")
    input median (ADU) std (ADU)
    >>> for index, path in enumerate(bias_files[:3]):
    ...     pixels = read_framedata(path).data
    ...     print(f'{index:5d} {np.median(pixels):12.2f} {np.std(pixels):9.2f}')
        0       102.58      4.32
        1       102.54      4.31
        2       102.62      4.31

    >>> # Combine the file inputs directly without keeping a separate loaded-image list.
    >>> master_bias = imcombine(bias_files, method='median', dtype='float32')

    >>> print(f'Bias frames: {len(bias_files)}; master: {master_bias.shape}, {master_bias.dtype}')
    Bias frames: 8; master: (256, 256), float32
    >>> print(f'Median bias level: {np.median(master_bias.data):.1f} {master_bias.unit}')
    Median bias level: 102.6 adu

The first three inputs have similar levels. Their spatial standard deviations
include detector structure as well as random noise; they are not read-noise
estimates. Inspect the whole sequence for drifts or outliers on real data.

The median limits the influence of isolated events. A mean with appropriate
sigma clipping is another choice; compare actual samples and the detector's
noise before selecting a rejection threshold. See
:doc:`../../modules/image/imcombine` for an explicit transient comparison.
``dtype='float32'`` bounds storage while allowing fractional combined values.

.. tip:: **Memory and performance for large bias sets**

    Passing ``bias_files`` directly avoids holding a separate list of loaded
    ``FrameData`` objects alongside the combiner's internal stack. For dozens
    or hundreds of large frames, combine with ``dtype='float32'``, set a
    ``memory_limit`` (tile budget), and enable ``use_disk_cache=True`` so
    internal copies use disk-backed memory maps. If you do not need error or
    flag arrays, set ``FRAMEDATA_DISABLE_UNCERTAINTY`` or
    ``FRAMEDATA_DISABLE_FLAGS`` on ``AstropopConfig`` *before* loading or
    combining frames. See :ref:`imcombine-memory-planning` for sizing details.

Inspect the spatial structure and save
---------------------------------------

.. plot:: _ext/workflow_figures.py plot_bias
    :include-source: false
    :alt: Master bias image, column profiles of one input and the master, and a histogram of input-minus-master pixel residuals.
    :caption: Combining preserves additive detector structure while reducing random variation. The residual histogram shows what subtraction removes from one input. That input contributed to the master, so its residual scatter is not an independent read-noise measurement.

A smooth master does not establish that the detector was stable throughout the
night. Compare bias frames from different times or temperatures when that is
relevant. The output uncertainty is the current combination scatter estimator,
not a direct measurement of the detector's read noise::

    >>> output = data.parent / 'reduced'
    >>> output.mkdir(exist_ok=True)
    >>> master_bias.write(output / 'master_bias.fits', overwrite=True)

    >>> print(f'Saved: master_bias.fits; units: {master_bias.unit}')
    Saved: master_bias.fits; units: adu

These examples overwrite their named derived products to allow rerunning a
notebook; they do not overwrite raw files. Continue with :doc:`master_flat`.

.. doctest::
    :hide:

    >>> _temporary.cleanup()
