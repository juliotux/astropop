Solve an observed field with Astrometry.net
===========================================

Start with a calibrated image containing isolated, unsaturated stars. Solve the
field, inspect the returned WCS and save the calibrated image. It uses a local Astrometry.net
installation and index files, rather than an online solver or a fit to already
identified counterparts.

The external calls below are recipes for your own observations. They are not
executed by documentation builds. For a complete executable offline example
with supplied observations and local counterparts, use
:doc:`astrometric_calibration`.

Prepare the image and solver
----------------------------

Install ``solve-field`` version 0.95 or newer, and indexes covering your field
and angular scale, as described in :doc:`../../modules/astrometry/index`. A working
Astropop installation alone does not install these resources. The example
assumes a field near RA 132.5 degrees, Dec 11.83 degrees and a scale around
0.5 arcsec per pixel. Replace all three estimates and the paths for your camera.

.. code-block:: pycon

    >>> from pathlib import Path  # doctest: +SKIP
    >>> from astropop.framedata import read_framedata  # doctest: +SKIP
    >>> from astropop.astrometry import AstrometryNetWrapper  # doctest: +SKIP

    >>> image_path = Path('reduced/science.fits')  # doctest: +SKIP
    >>> index_directory = Path('astrometry-indexes').resolve()  # doctest: +SKIP
    >>> frame = read_framedata(image_path)  # doctest: +SKIP
    >>> height, width = frame.shape  # doctest: +SKIP

    >>> print(f'Image: {width} columns by {height} rows; unit: {frame.unit}')  # doctest: +SKIP

    >>> options = {
    ...     'ra': 132.5,
    ...     'dec': 11.83,
    ...     'radius': 1.,
    ...     'scale-low': 0.4,
    ...     'scale-high': 0.6,
    ...     'scale-units': 'arcsecperpix',
    ...     'index-dir': str(index_directory),
    ...     'crpix-center': None,
    ... }  # doctest: +SKIP
    >>> solver = AstrometryNetWrapper()  # doctest: +SKIP

``'ra'`` and ``'dec'`` specify the approximate center in degrees; ``'radius'``
limits its search in degrees. ``'scale-low'`` and ``'scale-high'`` bound the
pixel scale in the specified ``'scale-units'``. ``'index-dir'`` adds a directory
to the index search. ``'crpix-center'`` places the reference pixel at the image
center; its presence selects the option, so its value is ``None``.
Use option names with hyphens, not configuration-file directives such as
``add_path``. An incorrect narrow position or scale constraint can exclude the
actual solution.

Solve and inspect the result
----------------------------

.. code-block:: pycon

    >>> # Pass a string path: solve_field forwards filenames directly to the CLI command.
    >>> solution = solver.solve_field(str(image_path), options=options,
    ...                               stdout_loglevel='INFO')  # doctest: +SKIP
    >>> center = solution.wcs.pixel_to_world((width - 1) / 2, (height - 1) / 2)  # doctest: +SKIP

    >>> print(f'Field center: {center.ra.deg:.6f}, {center.dec.deg:.6f} deg')  # doctest: +SKIP
    >>> print(f'Solver correspondences: {len(solution.correspondences)}')  # doctest: +SKIP
    >>> print(solution.header)  # doctest: +SKIP

The printed center and correspondence count depend on the input image and
indexes; there is no universal expected count. Inspect correspondence residuals
across the image and compare with independent reference stars. A returned WCS
does not by itself establish your required positional accuracy. Begin without
high-order distortion fitting; increase model complexity only when the field
coverage and residuals justify it.

Inspect the coordinate grid on the actual pixels:

.. code-block:: pycon

    >>> import matplotlib.pyplot as plt  # doctest: +SKIP
    >>> from astropy.visualization import simple_norm  # doctest: +SKIP

    >>> fig = plt.figure(figsize=(7, 6), layout='constrained')  # doctest: +SKIP
    >>> ax = fig.add_subplot(projection=solution.wcs)  # doctest: +SKIP
    >>> ax.imshow(frame.data, origin='lower', cmap='gray',
    ...           norm=simple_norm(frame.data, 'asinh', percent=99.5))  # doctest: +SKIP
    >>> ax.coords.grid(color='white', alpha=0.5)  # doctest: +SKIP
    >>> ax.set(xlabel='Right ascension', ylabel='Declination')  # doctest: +SKIP
    >>> plt.show()  # doctest: +SKIP

A grid overlay helps detect gross orientation or pointing errors. Use the
independent residual diagnostic in :doc:`astrometric_calibration` to assess
accuracy; a visually plausible grid is insufficient.

Attach the WCS and save
-----------------------

.. code-block:: pycon

    >>> # Save the fitted coordinates alongside the original calibrated pixels.
    >>> frame.wcs = solution.wcs  # doctest: +SKIP
    >>> output = image_path.with_name(image_path.stem + '_wcs.fits')  # doctest: +SKIP
    >>> frame.write(output, overwrite=True)  # doctest: +SKIP

    >>> print(f'Saved image and WCS: {output}')  # doctest: +SKIP

Assign the solution to ``frame.wcs`` before writing: solving returns an
``AstrometricSolution`` and does not attach it to your original frame. The
example overwrites its named derived output when rerun, leaving the input file
as supplied. Reopen the output to inspect its stored coordinate system.

Choose a different input interface
----------------------------------

To solve an already loaded frame instead of a filename, replace the solver call
with this alternative:

.. code-block:: pycon

    >>> from astropop.astrometry.astrometrynet import solve_astrometry_framedata  # doctest: +SKIP

    >>> solution = solve_astrometry_framedata(frame, options=options,
    ...                                       stdout_loglevel='INFO')  # doctest: +SKIP

If you already detected stars, pass their positions and relative brightnesses
instead of asking the solver to detect them again:

.. code-block:: pycon

    >>> from astropop.astrometry.astrometrynet import solve_astrometry_xy  # doctest: +SKIP
    >>> from astropop.photometry import background, starfind  # doctest: +SKIP

    >>> sky, rms = background(frame.data, mask=frame.mask)  # doctest: +SKIP
    >>> sources = starfind(frame.data, background=sky, noise=rms,
    ...                    threshold=5, mask=frame.mask)  # doctest: +SKIP

    >>> print(f'Detected source-list candidates: {len(sources)}')  # doctest: +SKIP

    >>> # This solver expects FITS pixel centers, so add one to the detected coordinates.
    >>> solution = solve_astrometry_xy(
    ...     sources['x'] + 1, sources['y'] + 1, sources['flux'],
    ...     width=width, height=height, image_header=frame.header,
    ...     options=options, stdout_loglevel='INFO')  # doctest: +SKIP

Astropop source detections are zero-based ``(x, y)`` coordinates. The source-list
wrapper writes the supplied coordinates directly into the solver's FITS table;
the ``+1`` converts these detections to FITS one-based coordinates. Image shape
is ``(height, width)``, including for nonsquare images. Do not swap these values
or add another offset when the source list is already one-based. See
:doc:`../../getting_started/conventions` for WCS origins.

All three interfaces return the same solution container. Choose one input
path for a given reduction, then attach, validate and save its WCS as above.
If solving fails, inspect the solver log, available indexes, source quality
and position/scale constraints before changing the scientific model.
Use the :ref:`solver failure-handling recipe <astrometry-failure-handling>`
to distinguish an unsolved field from a failed process and retain diagnostics.
