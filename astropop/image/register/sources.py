# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""Common detection, pairing and fitting for stellar registration."""

from __future__ import annotations

import abc
from functools import partial
import typing as _t

import numpy as np
import numpy.typing as _npt
from astropy.wcs import Sip as _Sip, WCS as _WCS

from ..._typing import ImageLike as _ImageLike, Window as _Window
from ...astrometry.logpolar.bundle import mutual_pairs
from . import transforms as _maps
from .base import _BaseRegister
from .transforms import Family as _Family, Transform as _Transform


class _SourceRegister(_BaseRegister):
    """Detect and rank stellar centroids in the selected registration window."""

    _default_family: _Family = 'similarity'

    def __init__(self, max_control_points: int = 50, detection_threshold: float = 5,
                 detection_function: (_t.Literal['segfind', 'daofind', 'starfind'] |
                                      _t.Callable[..., _t.Any]) = 'segfind',
                 window: _Window = None, *, transform: _Family | None = None, order: int = 2,
                 distortion: _WCS | _Sip | None = None, **detection_kwargs: _t.Any) -> None:
        super().__init__(window=window)
        from ...astrometry.core.validation import integer
        from ...photometry import background, daofind, segfind, starfind

        self._family: _Family = self._default_family if transform is None else transform
        if self._family not in _t.get_args(_Family):
            raise ValueError(f'Unknown registration transform {self._family!r}.')
        self._order = integer(order, 'order', minimum=2)
        if self._order > 4:
            raise ValueError('Polynomial order must be 2, 3 or 4.')
        self._sip = distortion.sip if isinstance(distortion, _WCS) else distortion
        if distortion is not None and not isinstance(self._sip, _Sip):
            raise ValueError('distortion requires a SIP object or a WCS with SIP coefficients.')

        funcs = {'segfind': segfind, 'starfind': starfind, 'daofind': daofind}
        detector = detection_function if callable(detection_function) else funcs[detection_function]
        self._sf = partial(detector, **detection_kwargs)
        self._bkg = background
        self._max_cntl_pts = integer(max_control_points, 'max_control_points', minimum=3)
        self._threshold = detection_threshold
        # Custom detectors may accept only the four positional arguments.
        self._pass_mask = detector in funcs.values() and 'mask' not in detection_kwargs

    def _centroids(self, image: _ImageLike, mask: _ImageLike | None) -> _npt.NDArray[np.float64]:
        """Return finite (x, y) positions in decreasing flux order."""
        bkg, rms = self._bkg(image, global_bkg=True, mask=mask)
        kwargs = {'mask': mask} if self._pass_mask else {}
        sources = self._sf(image, self._threshold, bkg, rms, **kwargs)
        xy = np.column_stack((sources['x'], sources['y'])).astype(float, copy=False)
        flux = np.asarray(sources['flux'], dtype=float)
        valid = np.isfinite(xy).all(axis=1) & np.isfinite(flux)
        order = np.argsort(-flux[valid], kind='stable')
        return xy[valid][order[:self._max_cntl_pts]]

    def compute_transform(self, image1: _ImageLike, image2: _ImageLike, mask1: _ImageLike | None = None,
                          mask2: _ImageLike | None = None) -> _Transform:
        """Fit a mapping in full detector coordinates, even with a window."""
        if self.window is None or (self._sip is None and self._family != 'polynomial'):
            return super().compute_transform(image1, image2, mask1, mask2)
        self._window_slices(np.asarray(image1), np.asarray(image2), self.window)
        return self._fit_pair(self._catalog(image1, mask1), self._catalog(image2, mask2), self._center(image1))

    def _catalog(self, image: _ImageLike, mask: _ImageLike | None) -> _npt.NDArray:
        """Restore the detector origin before fitting or applying SIP."""
        if self.window is None:
            return self._centroids(image, mask)
        data = np.asarray(image)
        section = self._window_slices(data, data, self.window)
        xy = self._centroids(data[section], None if mask is None else np.asarray(mask)[section])
        return xy + [section[1].start, section[0].start]

    def _compute_transform(self, image1: _ImageLike, image2: _ImageLike,
                           mask1: _ImageLike | None = None, mask2: _ImageLike | None = None) -> _Transform:
        return self._fit_pair(self._centroids(image1, mask1), self._centroids(image2, mask2), self._center(image1))

    @staticmethod
    def _center(image: _ImageLike) -> _npt.NDArray:
        return (np.array(np.shape(image)[::-1]) - 1) / 2

    def _fit_pair(self, reference: _npt.NDArray, moving: _npt.NDArray, center: _npt.NDArray) -> _Transform:
        """Associate stars and fit the requested motion in corrected pixels."""
        correction = None
        if self._sip is not None:
            correction = _maps.sip_map(self._sip, center)
            reference, moving = correction(reference), correction(moving)
        model = self._match(reference, moving, center)
        return model if correction is None else _maps.calibrated(model, correction)

    def _match(self, reference: _npt.NDArray, moving: _npt.NDArray, center: _npt.NDArray) -> _Transform:
        """Refit close neighbors after the first geometric solution."""
        minimum = max(3, int(np.ceil(0.3 * min(len(reference), len(moving)))))
        left, right = self._pairs(reference, moving, minimum)
        model = _maps.robust_fit(reference[left], moving[right], self._family, center, self._order, minimum)
        # The coarse search can swap close neighbors. Reassociate only
        # once, requiring mutual support under the fitted map.
        a, b = mutual_pairs(model(reference), moving, radius=1.0)
        if len(a) >= len(left) and set(zip(a, b)) != set(zip(left, right)):
            model = _maps.robust_fit(reference[a], moving[b], self._family, center, self._order, minimum)
        return model

    @abc.abstractmethod
    def _pairs(self, reference: _npt.NDArray, moving: _npt.NDArray,
               minimum: int) -> tuple[_npt.NDArray, _npt.NDArray]:
        """Identify corresponding indices without assuming a common order."""
