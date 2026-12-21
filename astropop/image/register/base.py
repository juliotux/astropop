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
from . import transforms as _maps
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

    @staticmethod
    def _apply_transform_image(image: _ImageLike, tform: _Transform,
                               cval: float = 0, order: int = 3) -> _npt.NDArray:
        """Apply the transform to an image."""
        # Preserve the input intensity scale instead of normalizing pixel values.
        image = np.array(image)
        cval = float(cval)

        return transform.warp(image, tform, mode='constant', cval=cval,
                              preserve_range=True, order=order)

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
                       cval: float | _t.Literal['median', 'mean'] = 'median',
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
            'median' or 'mean', these statistics will be computed as cval.
            Default: 'median'

        Returns
        -------
        reg_image
            Registered image according the transform computed by the class.
        mask
            Mask for the registered image.
        tform
            Sampling transform from reference to moving image coordinates.
        """
        if self.window is not None:
            self._window_slices(np.asarray(image1), np.asarray(image2), self.window)

        # ImageLike describes array-like inputs; this legacy path uses ndarray
        # operations. Narrow their types without copying or changing identity.
        image1 = _t.cast(_npt.NDArray, image1)
        image2 = _t.cast(_npt.NDArray, image2)

        # Identical arrays need no interpolation; return an identity transform.
        if np.array_equal(image1, image2, equal_nan=True):
            logger.info('Images are equal, skipping registering.')
            return (image1, np.zeros_like(image1, dtype=bool),
                    transform.AffineTransform(translation=(0, 0)))

        tform = self.compute_transform(image1, image2, mask1, mask2)
        data, mask = self._resample(image2, mask2, tform, cval)
        return data, mask, tform

    def _resample(self, image2: _npt.NDArray, mask2: _ImageLike | None, tform: _Transform,
                  cval: float | _t.Literal['median', 'mean']) -> tuple[_npt.NDArray, _npt.NDArray[np.bool_]]:
        if mask2 is None:
            mask2 = np.zeros_like(image2)
        mask2 = np.asarray(mask2)

        if cval == 'median':
            fill_value = np.nanmedian(image2)
        elif cval == 'mean':
            fill_value = np.nanmean(image2)
        else:
            fill_value = cval

        reg_image = self._apply_transform_image(image2, tform, cval=fill_value)
        logger.info('Filling registered image with cval=%.2f', fill_value)
        logger.info('Registering image with: '
                    'translation=%s, rotation=%.2f°',
                    tform.translation, np.rad2deg(tform.rotation))

        # Nearest-neighbor sampling preserves mask values; outside pixels are masked.
        mask = self._apply_transform_image(mask2.astype('f8'), tform, cval=1,
                                           order=0)
        mask = mask > 0
        return reg_image, mask

    def register_framedata(self, frame1: FrameData, frame2: FrameData,
                           cval: float | _t.Literal['median', 'mean'] = 'median',
                           inplace: bool = False) -> FrameData:
        """Align and transform a frame2 to match frame1.

        Parameters
        ----------
        frame1
            Reference image for registration.
        frame2
            Moving image for registration.
        cval
            Fill value for transformed pixels from outside the image. If
            'median' or 'mean', these statistics will be computed as cval.
            Default: 'median'
        inplace
            Perform the operation in original frame2 instance. The original
            data will be changed.

        Returns
        -------
        reg_frame
            Registered frame.
        """
        frame1 = check_framedata(frame1)
        frame2 = check_framedata(frame2)

        im1 = np.array(frame1.data)
        im2 = np.array(frame2.data)
        msk1 = frame1.mask
        msk2 = frame2.mask

        data, mask, tform = self.register_image(im1, im2, msk1, msk2,
                                                cval=cval)

        return self._registered_frame(frame2, data, mask, tform, inplace)

    def _registered_frame(self, frame2: FrameData, data: _npt.NDArray, mask: _npt.NDArray, tform: _Transform,
                          inplace: bool) -> FrameData:
        """Use the same sampling map for pixels, flags and uncertainties."""
        if inplace:
            reg_frame = frame2
        else:
            # Keep the frame copy policy responsible for memory-mapped storage.
            reg_frame = frame2.copy()

        reg_frame.data = data
        # Sample flag bits without interpolation between neighboring pixels.
        flags = frame2.flags
        if flags is not None:
            flags = self._apply_transform_image(flags, tform, cval=0, order=0)
            reg_frame.flags = flags
        reg_frame.add_flags(PixelMaskFlags.OUT_OF_BOUNDS |
                            PixelMaskFlags.MASKED,
                            mask)

        # Resample stored standard deviations separately from the nominal image.
        unct = frame2.get_uncertainty()
        if unct is not None:
            unct = self._apply_transform_image(unct, tform, cval=np.nan,
                                               order=1)
        reg_frame.uncertainty = unct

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
