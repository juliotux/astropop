"""FFT padding preserves signed lags, ambiguity resolution and grid independence."""

import numpy as np
import pytest

from astropop.astrometry.core.fft import fft_translation


@pytest.mark.parametrize('reflection', [True, False])
@pytest.mark.parametrize('sign', [1, -1])
def test_padding(reflection, sign):
    rng = np.random.default_rng(77)
    for span in (441, 228, 441):
        src = rng.uniform(-span, span, (200, 2))
        if reflection:
            src[:, 0] *= -1
        dst = src + np.array([343.0, -73.0]) * sign
        options = dict(highpass=True, smooth_sigma=1.25, max_bins=512)
        expected = fft_translation(src, dst, 2.0, **options)
        result = fft_translation(src, dst, 2.0, fast_padding=True, **options)
        np.testing.assert_allclose(result, expected, atol=1e-10, rtol=0)


def test_tied_peaks():
    src = np.array([[0.0, 0.0]])
    dst = np.array([[26.0, 0.0], [-26.0, 0.0]])
    assert fft_translation(src, dst, 1.0, smooth_sigma=0,
                           fast_padding=True) == fft_translation(src, dst, 1.0, smooth_sigma=0)
