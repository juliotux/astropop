Quality flags
=============

Astropop stores pixel and measurement quality as bit fields. Each member of an
``enum.Flag`` class has a power-of-two value; an integer can contain multiple
bits at once. FrameData uses ``PixelMaskFlags`` and aperture photometry uses
``PhotometryFlags``. Do not exchange those two schemas just because both use
integer arrays.

.. _pixel-mask-bit-map:

PixelMaskFlags: the eight-bit map
----------------------------------

Each pixel stores one ``uint8`` value. Bit positions are numbered from zero:
bit ``n`` contributes ``2**n`` when set. The table shows each flag on its own;
several rows can apply to the same pixel.

.. list-table:: Pixel-quality bits, from most to least significant
    :header-rows: 1
    :widths: 6 10 19 24 41

    * - Bit
      - Value
      - Binary byte
      - Member
      - Meaning
    * - 7
      - 128
      - ``1000 0000``
      - ``UNSPECIFIED``
      - A problem whose cause is not specified.
    * - 6
      - 64
      - ``0100 0000``
      - ``OUT_OF_BOUNDS``
      - Outside the original image bounds after registration.
    * - 5
      - 32
      - ``0010 0000``
      - ``COSMIC_RAY``
      - A pixel affected by a cosmic ray.
    * - 4
      - 16
      - ``0001 0000``
      - ``SATURATED``
      - A pixel above the adopted saturation threshold.
    * - 3
      - 8
      - ``0000 1000``
      - ``BAD``
      - A bad detector pixel.
    * - 2
      - 4
      - ``0000 0100``
      - ``DEAD``
      - A dead detector pixel.
    * - 1
      - 2
      - ``0000 0010``
      - ``MASKED`` / ``REMOVED``
      - Exclude this pixel in operations that respect ``frame.mask``.
    * - 0
      - 1
      - ``0000 0001``
      - ``INTERPOLATED``
      - Its value was interpolated from neighboring pixels.

``REMOVED`` is an alias of ``MASKED``, not an additional bit. Zero means no
bits are set. A flag records status; setting it does not itself detect a
defect, interpolate a value or remove a pixel from the data array.

For example, a saturated pixel explicitly excluded from calculations has
``SATURATED | MASKED = 16 + 2 = 18``, or ``0001 0010`` in binary:

.. list-table:: Decoding the combined value 18
    :header-rows: 1
    :stub-columns: 1

    * - Bit position
      - 7
      - 6
      - 5
      - 4
      - 3
      - 2
      - 1
      - 0
    * - Weight
      - 128
      - 64
      - 32
      - 16
      - 8
      - 4
      - 2
      - 1
    * - Set in 18
      - 0
      - 0
      - 0
      - **1**
      - 0
      - 0
      - **1**
      - 0

Only bit 1 determines ``frame.mask``. All other bits preserve reasons or
processing history for an explicit selection with ``mask_flags``.

Selecting any of several bits
-----------------------------

``mask_from_flags`` returns a Boolean array that is true wherever any requested
bit occurs. Supply flag members, not raw integer bit numbers. The optional
``allowed_flags_class`` rejects members of another flag class::

    >>> import numpy as np
    >>> from astropop.flags import mask_from_flags
    >>> from astropop.framedata import PixelMaskFlags

    >>> flags = np.array([0, PixelMaskFlags.MASKED.value,
    ...                   (PixelMaskFlags.MASKED | PixelMaskFlags.SATURATED).value])

    >>> mask_from_flags(flags, PixelMaskFlags.SATURATED).tolist()
    [False, False, True]

    >>> # The list selects pixels carrying either of these bits; both are not required.
    >>> mask_from_flags(flags, [PixelMaskFlags.MASKED, PixelMaskFlags.SATURATED],
    ...                 allowed_flags_class=PixelMaskFlags).tolist()
    [False, True, True]

FrameData's ``mask`` corresponds specifically to the ``MASKED`` bit. A pixel
marked only ``SATURATED`` is not automatically masked. Use ``add_flags`` to
record status and ``mask_pixels`` when an algorithm should exclude the pixel.
See :doc:`index` for storage and configuration behavior.

.. plot::
    :include-source: false
    :alt: Four pixel flag values and their decoded MASKED and SATURATED bit maps, demonstrating that saturation alone does not set the exclusion mask.
    :caption: Decode reasons separately from exclusion. Flag value 16 means saturated but usable under the current mask; value 18 carries both saturation and exclusion. Set the MASKED bit explicitly when saturation should exclude a sample.

    import matplotlib.pyplot as plt
    import numpy as np
    from astropop.flags import mask_from_flags
    from astropop.framedata import FrameData, PixelMaskFlags as F

    frame = FrameData(np.ones((2, 2)))
    frame.flags = np.array([[0, F.SATURATED.value],
                            [F.MASKED.value, (F.MASKED | F.SATURATED).value]],
                           dtype='uint8')
    saturated = mask_from_flags(frame.flags, F.SATURATED)
    fig, axes = plt.subplots(1, 3, figsize=(8, 2.8), layout='constrained')
    for ax, values, title in zip(axes, [frame.flags, saturated, frame.mask],
                                 ['Stored flag integers', 'SATURATED bit', 'MASKED bit → mask']):
        ax.imshow(values, origin='lower', cmap='Blues', vmin=0,
                  vmax=18 if values is frame.flags else 1)
        for row, column in np.ndindex(values.shape):
            value = int(values[row, column])
            ax.text(column, row, str(value), ha='center', va='center',
                    color='white' if value > values.max() / 2 else 'black')
        ax.set(title=title, xticks=[0, 1], yticks=[0, 1],
               xlabel='Column x', ylabel='Row y')

Combining flags
---------------

Image arithmetic accepts ``merge_flags='or'`` to combine all bits, ``'and'``
to keep only common bits, and ``'no_merge'`` for zero output flags. Missing
flags count as zero. Those masks mark the arithmetic result; they do not remove
operand values from arithmetic. Image combination instead excludes samples
with ``MASKED`` and marks output pixels that have no accepted samples. Its
output is not a bitwise accumulation of every input quality bit.

``merge_flag`` and ``merge_header`` expose the underlying merge operations for
custom workflows. ``merge_header`` uses ``'only_equal'`` for keys equal in all
headers, ``'first'`` for the first header, ``'selected_keys'`` for explicitly
named keys by first occurrence, or ``'no_merge'`` for an empty header. Always
specify the intended method when calling these lower-level helpers. Note that
``method='only_equal'`` expects already normalized headers (such as
``FrameData.header``): passing a raw FITS header containing structural,
commentary, or lowercase keys stripped during normalization can currently
produce an empty result.

For a custom array operation, inspect the lower-level flag strategies directly.
The example uses two-bit integer arrays so each result is visible::

    >>> from astropop.image._tools import merge_flag, merge_header

    >>> first = np.array([1, 2], dtype='uint8')
    >>> second = np.array([2, 2], dtype='uint8')

    >>> for method in ('or', 'and', 'no_merge'):
    ...     print(method, merge_flag(first, second, method=method).tolist())
    or [3, 2]
    and [0, 2]
    no_merge [0, 0]

Choose header merging independently of flag merging. ``'selected_keys'``
requires ``selected_keys``; the first occurrence supplies each selected value.
Here the filter agrees, but exposure time differs::

    >>> from astropy.io.fits import Header

    >>> first_header = Header({'FILTER': 'R', 'EXPTIME': 10})
    >>> second_header = Header({'FILTER': 'R', 'EXPTIME': 20})

    >>> for method in ('only_equal', 'first', 'selected_keys', 'no_merge'):
    ...     merged = merge_header(first_header, second_header, method=method,
    ...                           selected_keys=['EXPTIME'])
    ...     print(method, dict(merged))
    only_equal {'FILTER': 'R'}
    first {'FILTER': 'R', 'EXPTIME': 10}
    selected_keys {'EXPTIME': 10}
    no_merge {}

These operations return merged arrays/headers; they do not infer an exposure
policy or update an image's physical calibration. The arithmetic wrapper
applies the chosen strategies to its result.




Input and result diagnostics
----------------------------

.. list-table:: Symptoms, checks and recovery
    :header-rows: 1
    :widths: 24 40 36

    * - Symptom
      - Minimal diagnostic
      - Recovery and contract
    * - Mask or reason bits disappear
      - Inspect ``flags`` and ``mask`` before and after every operation and
        check whether flag storage is disabled.
      - Calibration clears flags; FITS interchange keeps Boolean masks.
        Adopt an explicit policy using :doc:`../../tutorials/diagnostics/quality_propagation`.

Reference/API
-------------

.. automodapi:: astropop.flags
    :no-inheritance-diagram:

.. automodapi:: astropop.image._tools
    :no-inheritance-diagram:


.. currentmodule:: None
