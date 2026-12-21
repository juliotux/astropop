# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""Translation from image intensities."""

from __future__ import annotations

from functools import partial
import typing as _t

from skimage import transform
from skimage.transform import AffineTransform as _AffineTransform

from ..._typing import ImageLike as _ImageLike, Window as _Window
from ...logger import logger
from .base import _BaseRegister


class CrossCorrelationRegister(_BaseRegister):
    """Register images using `~skimage.registration.phase_cross_correlation`.

    It uses cross-correlation to find a translation-only transform between
    two images. It obtains an initial estimate of the cross-correlation
    peak by an FFT and then refines the shift estimation by upsampling
    the DFT only in a small neighborhood of that estimate by means of a
    matrix-multiply DFT[1]_.

    Parameters
    ----------
    window
        Region used to estimate the transform, in NumPy (rows, columns) order.
        For example, ``(slice(100, 300), slice(200, 400))``. The same region
        is selected in both images; only its pixels are used for registration.
        Slices follow NumPy bounds and must have unit steps and select a
        non-empty region. The transform is applied to the full image.
        Default: `None` (use the full image).
    **kwargs
        Keyword arguments forwarded to
        `~skimage.registration.phase_cross_correlation`, such as:

        - ``upsample_factor`` (`int`, optional): Upsampling factor. Images are
          registered to within ``1 / upsample_factor`` of a pixel (default 1).
        - ``space`` (`str`, optional): ``"real"`` (default) or ``"fourier"``.
          Defines how the algorithm interprets input data.
        - ``disambiguate`` (`bool`, optional): Disambiguate periodic Fourier
          shifts using real-space cross-correlation in the overlapping area.
        - ``overlap_ratio`` (`float`, optional): Minimum allowed overlap ratio
          between images when masks are used by the underlying solver.

    Notes
    -----
    - Due to a bug in `~skimage.registration.phase_cross_correlation`,
      normalization is automatically disabled on scikit-image >= 0.19.
    - On older scikit-image versions (<= 0.21), ``return_error`` is set to
      ``'always'`` for compatibility with the expected return format.
    - Input masks passed to the registration methods are currently ignored
      during transform estimation. Use ``window`` to select a region.
    - A window requires real-space input (``space='real'``).

    References
    ----------
    .. [1] Guizar-Sicairos, M., Thurman, S. T., & Fienup, J. R. (2008),
       "Efficient subpixel image registration algorithms", Optics Letters,
       33(2), 156, :doi:`10.1364/OL.33.000156`,
       :bibcode:`2008OptL...33..156G`.

    Examples
    --------
    >>> import numpy as np
    >>> from astropop.framedata import FrameData
    >>> reference = np.zeros((24, 24))
    >>> reference[8:12, 10:14] = [[1, 2, 1, 0], [2, 5, 2, 1],
    ...                         [1, 3, 2, 0], [0, 1, 0, 0]]

    >>> # NumPy roll takes (dy, dx); reported registration shifts use (dx, dy).
    >>> moving = np.roll(reference, (2, -3), axis=(0, 1))

    >>> from astropop.image.register import CrossCorrelationRegister
    >>> register = CrossCorrelationRegister(upsample_factor=10)
    >>> transform = register.compute_transform(reference, moving)
    >>> print(np.round(transform.translation, 2).tolist())
    [-3.0, 2.0]
    """

    _name = 'cross-correlation'

    def __init__(self, window: _Window = None, **kwargs: _t.Any) -> None:
        """Configure phase correlation and require real-space data for a window."""
        super().__init__(window=window)
        if window is not None and kwargs.get('space', 'real').lower() != 'real':
            raise ValueError('window requires real-space image data.')
        import skimage
        from skimage.registration import phase_cross_correlation
        # Some scikit-image stubs omit the dynamically exported version.
        skimage_version: str = getattr(skimage, '__version__')
        if skimage_version >= '0.19':
            kwargs['normalization'] = None
        if skimage_version <= '0.21':
            kwargs['return_error'] = 'always'
        self._pcc = partial(phase_cross_correlation, **kwargs)

    def _compute_transform(self, image1: _ImageLike, image2: _ImageLike,
                           mask1: _ImageLike | None = None, mask2: _ImageLike | None = None,
                           ) -> _AffineTransform:
        """Estimate the translation from phase correlation, ignoring supplied masks.

        Convert the returned row/column displacement into an affine x/y transform
        with the sign convention expected by the registration application step.
        """
        if mask1 is not None or mask2 is not None:
            logger.debug("Masks are ignored in CrossCorrelationRegister.")
        # Phase correlation returns (dy, dx) for alignment; invert the sign for
        # the reference-to-moving sampling transform used by warp.
        dy, dx = self._pcc(image1, image2)[0]
        return transform.AffineTransform(translation=(-dx, -dy))
