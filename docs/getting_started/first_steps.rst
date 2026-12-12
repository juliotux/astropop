First steps with FrameData
==========================

:class:`~astropop.framedata.FrameData` keeps a two-dimensional image together
with the information needed to interpret its pixels:

.. list-table:: What a FrameData contains
    :header-rows: 1
    :widths: 30 70

    * - Attribute
      - Contents
    * - ``data``
      - Two-dimensional array of pixel values.
    * - ``unit``
      - Physical unit shared by the pixels and their uncertainties, such as ADU
        or electrons; dimensionless if unspecified.
    * - ``uncertainty``
      - Optional standard (1-sigma) uncertainty for each pixel, with the same
        shape as ``data``.
    * - ``flags`` / ``mask``
      - Optional per-pixel quality bits; ``mask`` is a Boolean mask derived from
        the ``MASKED`` bit, marking pixels to exclude.
    * - ``meta`` / ``header``
      - Two names for the same FITS header, holding observation metadata.
    * - ``wcs``
      - Optional world coordinate system relating pixel positions to sky
        coordinates.
    * - ``history`` / ``comment``
      - Separate lists of processing-history and comment strings.
    * - ``origin_filename``
      - Optional name of the source file.

See :doc:`../modules/framedata/index` for construction and storage details.

Check which installation the interpreter imports, especially when using a
notebook kernel (the version depends on your installation)::

    >>> import astropop

    >>> print('Astropop version:', astropop.__version__)  # doctest: +ELLIPSIS
    Astropop version: ...

Use explicit reduction functions rather than Python arithmetic operators on
FrameData::

    >>> import numpy as np
    >>> from astropop.framedata import FrameData
    >>> from astropop.image.imarith import imarith

    >>> image = FrameData(np.full((4, 4), 100.), uncertainty=2., unit='adu')

    >>> # Multiplying by an exact scalar scales the standard uncertainty too.
    >>> result = imarith(image, 2, '*')

    >>> print('result.data:', np.round(result.data, 6))
    result.data: [[200. 200. 200. 200.]
     [200. 200. 200. 200.]
     [200. 200. 200. 200.]
     [200. 200. 200. 200.]]
    >>> print('result.uncertainty:', np.round(result.uncertainty, 6))
    result.uncertainty: [[4. 4. 4. 4.]
     [4. 4. 4. 4.]
     [4. 4. 4. 4.]
     [4. 4. 4. 4.]]

Use :func:`~astropop.framedata.read_framedata` for existing files (for example,
``read_framedata('image.fits')``). Set optional-array
configuration **before loading or creating frames** when memory savings are
required; see :ref:`optional-frame-arrays`. Continue with
:doc:`../tutorials/ccd_reduction/index` for a complete offline
FITS-to-photometry example, :doc:`../tutorials/index` for all workflows, or
:doc:`../modules/index` for module explanations and API references.
