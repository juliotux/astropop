Photometric measurements
========================

Start with a calibrated image and its noise/mask information. Stacked-image
photometry produces a measurement table; magnitude calibration also requires
a solved WCS and local standards from :doc:`../astrometry_catalogs/index`.
The light curve uses a separate individual-exposure sequence with the same
calibration masters, not the stacked image. Each workflow saves measurements
and quality information. The three synthetic workflows run offline with
:doc:`../../getting_started/examples`; :doc:`real_data_hd5980` (OPD stacked
photometry) and :doc:`real_data_toi1853` (SPARC4 channel 1 light curve) ship
pre-computed results with downloadable full-reduction notebooks.

.. toctree::
    :maxdepth: 1

    photometry
    photometric_calibration
    light_curve
    real_data_hd5980
    real_data_toi1853
