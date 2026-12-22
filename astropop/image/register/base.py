# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""Shared pairwise image and FrameData registration operations."""

from __future__ import annotations

import abc
import typing as _t

import numpy as np
import numpy.typing as _npt
from skimage import transform

from ..._typing import ImageLike as _ImageLike, Window as _Window
from ...framedata import FrameData, PixelMaskFlags, check_framedata
from ...logger import logger
from . import resampling, transforms as _maps
from .resampling import Interpolation as _Interpolation
from .transforms import Transform as _Transform


_keywords = {
    'method': 'HIERARCH astropop registration',
    'shift_x': 'HIERARCH astropop registration_shift_x',
    'shift_y': 'HIERARCH astropop registration_shift_y',
    'rotation': 'HIERARCH astropop registration_rot',
}


class _BaseRegister(abc.ABC):
    """Base class for image registration estimators.

    Parameters
    ----------
    window
        Optional tuple of two slices ``(rows, columns)`` with unit steps
        selecting the image region used to estimate the transform.
        Default: `None` (use the full image).

    Notes
    -----
    Subclasses must implement ``_compute_transform(image1, image2, mask1=None,
    mask2=None)`` and set the class attribute ``_name`` recorded in output
    frame metadata.
    """

    _name = None

    def __init__(self, window: _Window = None) -> None:
        """Validate optional row and column slices with unit steps and store the window."""
        if window is not None:
            if (not isinstance(window, tuple) or len(window) != 2
                    or not all(isinstance(i, slice) for i in window)):
                raise ValueError('window must be a tuple of two slices '
                                 '(rows, columns).')
            if any(i.step not in (None, 1) for i in window):
                raise ValueError('window slices must have unit steps.')
        self.window = window

    def _window_slices(self, image1: _npt.NDArray, image2: _npt.NDArray,
                       window: tuple[slice, slice]) -> tuple[slice, slice]:
        """Validate and normalize the window against both image shapes."""
        if image1.ndim != 2 or image1.shape != image2.shape:
            raise ValueError('Window registration requires matching 2D shapes.')
        slices = []
        for section, size in zip(window, image1.shape):
            start, stop, _ = section.indices(size)
            if start >= stop:
                raise ValueError('window must select a non-empty image region.')
            slices.append(slice(start, stop))
        return tuple(slices)

    @abc.abstractmethod
    def _compute_transform(self, image1: _ImageLike, image2: _ImageLike,
                           mask1: _ImageLike | None = None, mask2: _ImageLike | None = None,
                           ) -> _Transform:
        """Compute the transform to register image2 to image1."""

    def compute_transform(self, image1: _ImageLike, image2: _ImageLike,
                          mask1: _ImageLike | None = None, mask2: _ImageLike | None = None,
                          ) -> _Transform:
        """Compute the transform to register image2 to image1.

        Parameters
        ----------
        image1
            Reference image for registration.
        image2
            Moving image for registration.
        mask1, mask2
            Masks for images 1 and 2.
            Default: `None`

        Returns
        -------
        tform
            Transform in full-image coordinates.

        Notes
        -----
        Only pixels inside the configured ``window`` are used to estimate
        the transform.
        """
        if self.window is None:
            return self._compute_transform(image1, image2, mask1, mask2)

        image1, image2 = np.asarray(image1), np.asarray(image2)
        window = self._window_slices(image1, image2, self.window)
        mask1 = None if mask1 is None else np.asarray(mask1)[window]
        mask2 = None if mask2 is None else np.asarray(mask2)[window]
        tform = self._compute_transform(image1[window], image2[window], mask1, mask2)
        if isinstance(tform, _maps.PixelMap):
            raise TypeError('Expected a window-local affine transform.')
        # The algorithm returns a mapping from reference to moving pixels.
        # Translate its local window coordinates back to full-image coordinates.
        origin = transform.AffineTransform(
            translation=(window[1].start, window[0].start)).params
        return transform.AffineTransform(
            matrix=origin @ tform.params @ np.linalg.inv(origin))

    def register_image(self, image1: _ImageLike, image2: _ImageLike,
                       mask1: _ImageLike | None = None, mask2: _ImageLike | None = None,
                       cval: float | _t.Literal['median', 'mean'] = 'median', *,
                       interpolation: _Interpolation = 'cubic', conserve_flux: bool = True,
                       ) -> tuple[_npt.NDArray, _npt.NDArray[np.bool_], _Transform]:
        """Align and transform an image2 to match image1.

        Parameters
        ----------
        image1
            Reference image for registration.
        image2
            Moving image for registration.
        mask1, mask2
            Masks for images 1 and 2.
            Default: `None`
        cval
            Fill value for transformed pixels from outside the image. If
            'median' or 'mean', use valid moving-image pixels.
            Default: 'median'
        interpolation
            ``nearest`` copies a sample, ``bilinear`` mixes four pixels,
            ``cubic`` uses cubic convolution (default), ``lanczos3`` a
            windowed sinc, ``adaptive`` a Gaussian matched to local scale
            and ``overlap`` the areas of intersecting pixels.
        conserve_flux
            For counts per pixel (default True), integrate overlap areas or
            scale interpolated values by local pixel area. Use False for
            surface brightness. Only overlap integrates pixel footprints.

        Returns
        -------
        reg_image
            Registered image according the transform computed by the class.
        mask
            Mask for the registered image.
        tform
            Sampling transform from reference to moving image coordinates.
        """
        resampling.validate(interpolation, conserve_flux)
        ref, mov = np.asarray(image1), np.asarray(image2)
        model = self._registration_map(ref, mov, mask1, mask2)
        if model is None:
            return ref, resampling.invalid_pixels(mov, mask2), transform.AffineTransform()
        result = resampling.resample(mov, mask2, model, cval, interpolation, conserve_flux)
        return result.data, result.mask, model

    def _registration_map(self, ref: _npt.NDArray, mov: _npt.NDArray, mask1: _ImageLike | None,
                          mask2: _ImageLike | None) -> _Transform | None:
        """Skip interpolation for identical arrays, including at NaNs."""
        if self.window is not None:
            self._window_slices(ref, mov, self.window)
        if np.array_equal(ref, mov, equal_nan=True):
            logger.info('Images are equal, skipping registering.')
            return None
        return self.compute_transform(ref, mov, mask1, mask2)

    def register_framedata(self, frame1: FrameData, frame2: FrameData,
                           cval: float | _t.Literal['median', 'mean'] = 'median',
                           inplace: bool = False, *, interpolation: _Interpolation = 'cubic',
                           conserve_flux: bool = True) -> FrameData:
        """Align and transform a frame2 to match frame1.

        Parameters
        ----------
        frame1
            Reference image for registration.
        frame2
            Moving image for registration.
        cval
            Fill value for transformed pixels from outside the image. If
            'median' or 'mean', use valid moving-image pixels.
            Default: 'median'
        inplace
            Perform the operation in original frame2 instance. The original
            data will be changed.
        interpolation
            ``nearest`` copies a sample, ``bilinear`` mixes four pixels,
            ``cubic`` uses cubic convolution (default), ``lanczos3`` a
            windowed sinc, ``adaptive`` a Gaussian matched to local scale
            and ``overlap`` the areas of intersecting pixels.
        conserve_flux
            For counts per pixel (default True), integrate overlap areas or
            scale interpolated values by local pixel area. Use False for
            surface brightness. Only overlap integrates pixel footprints.

        Returns
        -------
        reg_frame
            Registered frame. Standard deviations use squared projection
            weights for independent input pixels. Output pixels may be
            correlated. No covariance matrix is stored.
        """
        resampling.validate(interpolation, conserve_flux)
        frame1 = check_framedata(frame1)
        frame2 = check_framedata(frame2)
        model = self._registration_map(frame1.data, frame2.data, frame1.mask, frame2.mask)
        return self._registered_frame(frame2, model, cval, inplace, interpolation, conserve_flux)

    def _registered_frame(self, frame2: FrameData, model: _Transform | None, cval: float | _t.Literal['median', 'mean'],
                          inplace: bool, interpolation: _Interpolation, conserve_flux: bool) -> FrameData:
        """Project the moving frame before replacing any of its arrays."""
        reg_frame = frame2 if inplace else frame2.copy()
        if model is None:
            # Keep the reference pixels untouched, even for smoothing
            # kernels. Clear disabled storage on in-place calls as well.
            tform = transform.AffineTransform()
            if frame2.flags is None:
                reg_frame.flags = None
            if frame2.uncertainty is None:
                reg_frame.uncertainty = None
            invalid = ~np.isfinite(frame2.data)
            if invalid.any():
                reg_frame.add_flags(PixelMaskFlags.MASKED, invalid)
        else:
            tform = model
            result = resampling.resample(frame2.data, frame2.mask, model, cval, interpolation, conserve_flux,
                                         frame2.uncertainty, frame2.flags)
            reg_frame.data = result.data
            reg_frame.uncertainty = result.uncertainty
            reg_frame.flags = result.flags
            reg_frame.add_flags(PixelMaskFlags.MASKED, result.mask)
            reg_frame.add_flags(PixelMaskFlags.OUT_OF_BOUNDS, result.outside)

        sx, sy = tform.translation
        theta = np.rad2deg(tform.rotation)
        reg_frame.meta[_keywords['method']] = self._name
        reg_frame.meta[_keywords['shift_x']] = sx
        reg_frame.meta[_keywords['shift_y']] = sy
        reg_frame.meta[_keywords['rotation']] = theta

        if reg_frame.wcs is not None:
            logger.warning('WCS in frame2 is not None. Due to the transform it'
                           ' will be erased.')
            reg_frame.wcs = None

        return reg_frame
