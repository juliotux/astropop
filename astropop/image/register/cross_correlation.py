# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""Translation from image intensities."""

from __future__ import annotations

from functools import partial
import typing as _t

import numpy as np
from numpy.typing import ArrayLike, NDArray
from skimage.transform import AffineTransform as _AffineTransform

from ..._typing import ImageLike as _ImageLike, Window as _Window
from ...astrometry.core.validation import integer, positive_scalar, vector
from ...astrometry.logpolar.bundle import mutual_pairs
from . import correlation
from .base import _BaseRegister
from .result import RegistrationResult, stellar_result


class CrossCorrelationRegister(_BaseRegister):
    """Register images using `~skimage.registration.phase_cross_correlation`.

    It uses cross-correlation to find a translation-only transform between
    two images. It obtains an initial estimate of the cross-correlation
    peak by an FFT and then refines the shift estimation by upsampling
    the DFT only in a small neighborhood of that estimate by means of a
    matrix-multiply DFT [1]_.

    Parameters
    ----------
    window
        Region used to estimate the transform, in NumPy (rows, columns) order.
        For example, ``(slice(100, 300), slice(200, 400))``. The same region
        is selected in both images; only its pixels are used for registration.
        Slices follow NumPy bounds and must have unit steps and select a
        non-empty region. The transform is applied to the full image.
        Default: `None` (use the full image).
    initial_offset
        Predicted (dx, dy) in detector pixels for a bounded search.
    search_radius
        Search within this radius in pixels of the prediction. By default
        search the full image.
    stretch
        Positive intensity scale for an optional inverse hyperbolic sine
        stretch after median subtraction. Default is no stretch.
    min_matches
        When positive, require this many mutual stellar matches within
        1.5 pixels of the peak prediction and at least 30% of the
        smaller catalog. Refine with their mean offset. Default zero
        disables stellar validation.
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
    - Nonempty masks, nonfinite pixels and bounded searches use normalized
      correlation over valid pixels [2]_. For ``upsample_factor > 1``,
      round a local parabolic peak fit to the requested grid.
    - Astropop masks are True at excluded pixels.
    - A window requires real-space input (``space='real'``).

    References
    ----------
    .. [1] Guizar-Sicairos, M., Thurman, S. T., & Fienup, J. R. (2008),
       "Efficient subpixel image registration algorithms", Optics Letters,
       33(2), 156, :doi:`10.1364/OL.33.000156`,
       :bibcode:`2008OptL...33..156G`.
    .. [2] Padfield, D. (2012), "Masked Object Registration in the Fourier
       Domain", IEEE Transactions on Image Processing, 21, 2706,
       :doi:`10.1109/TIP.2011.2181402`.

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

    def __init__(self, window: _Window = None, *, initial_offset: ArrayLike = (0, 0),
                 search_radius: float | None = None, stretch: float | None = None, min_matches: int = 0,
                 **kwargs: _t.Any) -> None:
        """Configure phase correlation and require real-space data for a window."""
        super().__init__(window=window)
        if window is not None and kwargs.get('space', 'real').lower() != 'real':
            raise ValueError('window requires real-space image data.')
        self._initial = vector(initial_offset, 2, 'initial_offset')
        self._limit = None if search_radius is None else positive_scalar(search_radius, 'search_radius')
        if self._limit is None and self._initial.any():
            raise ValueError('initial_offset requires search_radius.')
        self._stretch = None if stretch is None else positive_scalar(stretch, 'stretch')
        self._minimum = integer(min_matches, 'min_matches', minimum=0)
        self._fourier = kwargs.get('space', 'real').lower() == 'fourier'
        if self._fourier and (search_radius is not None or stretch is not None or self._minimum):
            raise ValueError('Bounded, stretched and stellar-validated searches require real-space input.')
        import skimage
        from skimage.registration import phase_cross_correlation
        # Some scikit-image stubs omit the dynamically exported version.
        skimage_version: str = getattr(skimage, '__version__')
        if skimage_version >= '0.19':
            kwargs['normalization'] = None
        if skimage_version <= '0.21':
            kwargs['return_error'] = 'always'
        self._pcc = partial(phase_cross_correlation, **kwargs)

    def _pixel_shift(self, ref: NDArray, mov: NDArray, mask1: _ImageLike | None,
                     mask2: _ImageLike | None, diagnostics: bool) -> tuple[NDArray, float | None]:
        if any(mask is not None and np.shape(mask) != data.shape for data, mask in ((ref, mask1), (mov, mask2))):
            raise ValueError('Mask and image shapes must agree.')
        masked = any(mask is not None and np.any(mask) for mask in (mask1, mask2))
        normalized = masked or self._limit is not None or not (np.isfinite(ref).all() and np.isfinite(mov).all())
        if self._fourier and normalized:
            raise ValueError('Masked correlation requires real-space input.')
        if normalized or self._stretch is not None:
            a, valid_a = correlation.prepare(ref, mask1, self._stretch)
            b, valid_b = correlation.prepare(mov, mask2, self._stretch)
            if normalized:
                opts = self._pcc.keywords
                return correlation.correlate(a, b, valid_a, valid_b, self._initial, self._limit,
                                             opts.get('overlap_ratio', 0.3), opts.get('upsample_factor', 1))
            ref, mov = a, b

        # Convert the alignment shift to a reference-to-moving sampling map.
        dy, dx = self._pcc(ref, mov)[0]
        shift = np.array([-dx, -dy])
        ambiguity = None
        if diagnostics and not self._fourier:
            ambiguity = correlation.ambiguity(ref, mov, shift)
        return shift, ambiguity

    def _measure(self, ref: NDArray, mov: NDArray, mask1: _ImageLike | None, mask2: _ImageLike | None,
                 diagnostics: bool, origin: tuple[int, int], shape: tuple[int, ...]) -> RegistrationResult:
        shift, ambiguity = self._pixel_shift(ref, mov, mask1, mask2, diagnostics)
        if not self._minimum:
            return RegistrationResult(_AffineTransform(translation=shift), ambiguity=ambiguity)

        from .source_matching import SourceMatchingRegister

        detector = SourceMatchingRegister()
        src = detector._centroids(ref, mask1, 3)
        dst = detector._centroids(mov, mask2, 3)
        left, right = mutual_pairs(src + shift, dst, radius=1.5)
        if len(left) < max(self._minimum, 0.3 * min(len(src), len(dst))):
            raise RuntimeError('Insufficient stellar matches to confirm the correlation peak.')
        src, dst = src[left] + origin, dst[right] + origin
        refined = (dst - src).mean(axis=0)
        if self._limit is not None and np.linalg.norm(refined - self._initial) > self._limit:
            raise RuntimeError('Stellar refinement outside search radius.')
        model = _AffineTransform(translation=refined)
        if not diagnostics:
            return RegistrationResult(model)
        return stellar_result(model, src, dst, np.ones(len(src), dtype=bool), shape, 'translation', None, 3, ambiguity)

    def estimate(self, image1: _ImageLike, image2: _ImageLike, mask1: _ImageLike | None = None,
                 mask2: _ImageLike | None = None) -> RegistrationResult:
        """Estimate a shift and measure the strength of competing peaks.

        Parameters
        ----------
        image1, image2
            Reference and moving images.
        mask1, mask2
            Optional exclusion masks for each image. True excludes a pixel.

        Returns
        -------
        result
            Translation and peak ambiguity. With stellar validation, also
            include the matched centroids and their residuals.
        """
        ref, mov = np.asarray(image1), np.asarray(image2)
        shape = ref.shape
        origin = (0, 0)
        if self.window is not None:
            section = self._window_slices(ref, mov, self.window)
            origin = (section[1].start, section[0].start)
            ref, mov = ref[section], mov[section]
            mask1 = None if mask1 is None else np.asarray(mask1)[section]
            mask2 = None if mask2 is None else np.asarray(mask2)[section]
        return self._measure(ref, mov, mask1, mask2, True, origin, shape)

    def _compute_transform(self, image1: _ImageLike, image2: _ImageLike,
                           mask1: _ImageLike | None = None, mask2: _ImageLike | None = None) -> _AffineTransform:
        result = self._measure(np.asarray(image1), np.asarray(image2), mask1, mask2, False, (0, 0), np.shape(image1))
        return _t.cast(_AffineTransform, result.transform)
