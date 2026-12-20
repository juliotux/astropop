"""Exercise an installed wheel outside the source tree."""

import numpy as np

from astropop.astrometry import _core
from astropop.astrometry.matchers import QuadHashMatcher
from astropop.astrometry.quadhash import HAS_C_EXT

if not HAS_C_EXT:
    raise RuntimeError('Native astrometry backend unavailable')

print(_core.__file__)
xy = np.random.default_rng(52).uniform(50, 974, (20, 2))
shift = [2.25, -3.5]
result = QuadHashMatcher().match(xy, xy + shift)
np.testing.assert_allclose(result.transform.translation, shift, atol=1e-8)
