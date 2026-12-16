Real-data reductions
====================

End-to-end tutorials using real astronomical images and benchmark datasets.
Each page is a pre-executed Jupyter notebook rendered directly in the
documentation with all printed tables and figures embedded; download any
``.ipynb`` file from the page header to inspect or re-run it locally.

.. list-table::
    :header-rows: 1
    :widths: 26 24 50

    * - Tutorial
      - Dataset & Scope
      - Steps Covered
    * - :doc:`real_data_m67`
      - M67 open cluster (POSS-I, ``photutils-datasets``) — *Aperture photometry only*
      - Load a FITS image into ``FrameData``, model 2D sky background and RMS, detect stars with ``daofind``, run ``aperture_photometry`` with ``PhotometryFlags``, inspect flux and local-sky distributions, fit a radial Moffat PSF, and compare fixed vs. ``r='auto'`` apertures.
    * - :doc:`real_data_hd5980`
      - HD 5980 in the SMC (OPD 60 cm + Ixon, *V* band) — *CCD reduction, WCS & calibration*
      - Normalize comma-decimal FITS headers, build and inspect master bias/flat frames and histograms, calibrate and register science frames, measure aperture photometry in electrons, solve TAN-SIP WCS with Astrometry.net, and fit a *V*-band zero point against Gaia DR3 GSPC.
    * - :doc:`real_data_toi1853`
      - TOI 1853 (SPARC4 channel 1, *g* band) — *Differential light curve*
      - Build and inspect master bias/flat calibrations and histograms, measure reference-frame source flux/sky distributions, stream cross-correlation photometry without resampling, convert ``JD_UTC`` to ``BJD_TDB``, and vet comparison stars (isolating a Delta Scuti variable).
    * - :doc:`real_data_sparc4`
      - Hilt 781 (SPARC4 channel 1, ``L2`` + ``L4``) — *Dual-beam polarimetry*
      - Build master zero and polarimetric dome-flat frames with histograms, classify Savart O/E pairs once, inspect O/E local-sky and Moffat beam profiles, solve ordinary-beam WCS with Astrometry.net, calibrate total intensity against Pan-STARRS1 DR2, and fit half-wave and quarter-wave Stokes parameters.

.. note::

    The SPARC4 tutorials below (``real_data_toi1853`` and ``real_data_sparc4``)
    present simplified educational reductions using ``astropop`` building
    blocks. For full, science-ready SPARC4 data reduction, use the official
    `sparc4-pipeline <https://github.com/sparc4-dev/sparc4-pipeline>`_.

.. toctree::
    :maxdepth: 1

    real_data_m67
    real_data_hd5980
    real_data_toi1853
    real_data_sparc4
