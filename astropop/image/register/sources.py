# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""Common detection, pairing and fitting for stellar registration."""

from __future__ import annotations

import abc
from dataclasses import dataclass
from functools import partial
import typing as _t

import numpy as np
import numpy.typing as _npt
from astropy.wcs import Sip as _Sip, WCS as _WCS

from ..._typing import ImageLike as _ImageLike, Window as _Window
from ...astrometry.logpolar.bundle import mutual_pairs
from . import transforms as _maps
from .base import _BaseRegister
from .result import RegistrationResult, _competition, stellar_result
from .transforms import Family as _Family, Transform as _Transform


_Threshold = float | _t.Sequence[float]
_Loader = _t.Callable[[int, float], _npt.NDArray]


@dataclass
class _Fit:
    """A model and its associations in the fitting plane."""

    model: _Transform
    left: _npt.NDArray
    right: _npt.NDArray
    keep: _npt.NDArray
    family: _Family = 'translation'
    order: int | None = None


class _SourceRegister(_BaseRegister):
    """Detect and rank stellar centroids in the selected registration window."""

    _default_family: _Family = 'similarity'
    _radius = 1.0

    def __init__(self, max_control_points: int = 50, detection_threshold: _Threshold = 5,
                 detection_function: (_t.Literal['segfind', 'daofind', 'starfind'] |
                                      _t.Callable[..., _t.Any]) = 'segfind',
                 window: _Window = None, *, transform: _Family | None = None, order: int = 2,
                 distortion: _WCS | _Sip | None = None, **detection_kwargs: _t.Any) -> None:
        super().__init__(window=window)
        from ...astrometry.core.validation import integer, positive_scalar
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
        thresholds = np.atleast_1d(detection_threshold)
        if thresholds.ndim != 1 or not thresholds.size:
            raise ValueError('Expected a scalar or a nonempty sequence of detection thresholds.')
        self._thresholds = tuple(positive_scalar(t, 'detection_threshold') for t in thresholds)
        # Custom detectors may accept only the four positional arguments.
        self._pass_mask = detector in funcs.values() and 'mask' not in detection_kwargs

    def _centroids(self, image: _ImageLike, mask: _ImageLike | None, threshold: float) -> _npt.NDArray:
        """Return finite (x, y) positions in decreasing flux order."""
        bkg, rms = self._bkg(image, global_bkg=True, mask=mask)
        kwargs = {'mask': mask} if self._pass_mask else {}
        sources = self._sf(image, threshold, bkg, rms, **kwargs)
        xy = np.column_stack((sources['x'], sources['y'])).astype(float, copy=False)
        flux = np.asarray(sources['flux'], dtype=float)
        valid = np.isfinite(xy).all(axis=1) & np.isfinite(flux)
        return self._rank(xy[valid], flux[valid])

    def _rank(self, xy: _npt.NDArray, flux: _npt.NDArray) -> _npt.NDArray:
        order = np.argsort(-flux, kind='stable')
        return xy[order[:self._max_cntl_pts]]

    def compute_transform(self, image1: _ImageLike, image2: _ImageLike, mask1: _ImageLike | None = None,
                          mask2: _ImageLike | None = None) -> _Transform:
        """Fit a mapping in full detector coordinates, even with a window."""
        if self.window is None or (self._sip is None and self._family not in ('polynomial', 'auto')):
            return super().compute_transform(image1, image2, mask1, mask2)
        self._window_slices(np.asarray(image1), np.asarray(image2), self.window)
        return self._compute_transform(image1, image2, mask1, mask2)

    def _catalog(self, image: _ImageLike, mask: _ImageLike | None, threshold: float) -> _npt.NDArray:
        """Restore the detector origin before fitting or applying SIP."""
        if self.window is None:
            return self._centroids(image, mask, threshold)
        data = np.asarray(image)
        section = self._window_slices(data, data, self.window)
        xy = self._centroids(data[section], None if mask is None else np.asarray(mask)[section], threshold)
        return xy + [section[1].start, section[0].start]

    def _solve(self, load: _Loader, center: _npt.NDArray) -> tuple[_Fit, float]:
        """Retry both catalogs at a common depth only after a failed fit."""
        thresholds = iter(self._thresholds)
        threshold = next(thresholds)
        while True:
            try:
                return self._match(load(0, threshold), load(1, threshold), center), threshold
            except (ValueError, RuntimeError, np.linalg.LinAlgError):
                retry = next(thresholds, None)
                if retry is None:
                    raise
                threshold = retry

    def _pair(self, image1: _ImageLike, image2: _ImageLike, mask1: _ImageLike | None,
              mask2: _ImageLike | None, *, cropped: bool, diagnostics: bool) -> RegistrationResult:
        center = (np.array(np.shape(image1)[::-1]) - 1) / 2
        correction = None if self._sip is None else _maps.sip_map(self._sip, center)
        catalogs = {}
        detect = self._centroids if cropped else self._catalog

        def load(i: int, threshold: float) -> _npt.NDArray:
            xy = detect((image1, image2)[i], (mask1, mask2)[i], threshold)
            catalogs[i] = xy
            return xy if correction is None else correction(xy)

        fit, threshold = self._solve(load, center)
        model = fit.model if correction is None else _maps.calibrated(fit.model, correction)
        if not diagnostics:
            return RegistrationResult(model)
        ref, mov = catalogs[0], catalogs[1]
        ambiguity = _competition(model(ref), mov, int(fit.keep.sum()), self._radius)
        return stellar_result(model, ref[fit.left], mov[fit.right], fit.keep, np.shape(image1), fit.family,
                              fit.order, threshold, ambiguity)

    def estimate(self, image1: _ImageLike, image2: _ImageLike, mask1: _ImageLike | None = None,
                 mask2: _ImageLike | None = None) -> RegistrationResult:
        """Estimate a transform and measure its support across the detector.

        Parameters
        ----------
        image1, image2
            Reference and moving images.
        mask1, mask2
            Optional exclusion masks for each image. True excludes a pixel.

        Returns
        -------
        result
            Sampling map, full-image stellar positions, inlier selection
            and residual statistics for the successful detection threshold.
        """
        if self.window is not None:
            self._window_slices(np.asarray(image1), np.asarray(image2), self.window)
        return self._pair(image1, image2, mask1, mask2, cropped=False, diagnostics=True)

    def _compute_transform(self, image1: _ImageLike, image2: _ImageLike,
                           mask1: _ImageLike | None = None, mask2: _ImageLike | None = None) -> _Transform:
        cropped = self._sip is None and self._family not in ('polynomial', 'auto')
        return self._pair(image1, image2, mask1, mask2, cropped=cropped, diagnostics=False).transform

    def _fit(self, reference: _npt.NDArray, moving: _npt.NDArray, left: _npt.NDArray, right: _npt.NDArray,
             center: _npt.NDArray, minimum: int) -> _Fit:
        src, dst = reference[left], moving[right]
        family, order = self._family, self._order
        if family == 'auto':
            family, order = _maps.select_model(src, dst, center, order)
        model, keep = _maps.robust_fit(src, dst, family, center, order, minimum)
        return _Fit(model, left, right, keep, family, order if family == 'polynomial' else None)

    def _match(self, reference: _npt.NDArray, moving: _npt.NDArray, center: _npt.NDArray) -> _Fit:
        """Refit close neighbors after the first geometric solution."""
        minimum = max(3, int(np.ceil(0.3 * min(len(reference), len(moving)))))
        left, right = self._pairs(reference, moving, minimum)
        fit = self._fit(reference, moving, left, right, center, minimum)
        a, b = mutual_pairs(fit.model(reference), moving, radius=1.0)
        if len(a) >= len(left) and set(zip(a, b)) != set(zip(left, right)):
            fit = self._fit(reference, moving, a, b, center, minimum)
        return fit

    @abc.abstractmethod
    def _pairs(self, reference: _npt.NDArray, moving: _npt.NDArray,
               minimum: int) -> tuple[_npt.NDArray, _npt.NDArray]:
        """Identify corresponding indices without assuming a common order."""
