# Python Code Style (Classic Astropy / YAPF / PEP 8)

Follow PEP 8, NumPyDoc, and classic (pre-Black) Astropy conventions for all
Python code. Never use Black or Ruff vertical-explosion formatting.

- **Line length:** 120 characters max for code; 79 characters max for docstrings
  and comments (PEP 8 / NumPyDoc).
- **Quotes:** Use single quotes (`'...'`) for strings and dictionary keys; use
  double quotes (`"..."`) only for docstrings (`"""..."""`) or strings
  containing single quotes.
- **Bin-packed wrapping:** Pack as many arguments, list elements, or dict
  entries onto a single line as fit within the 120-character limit. Never put
  one item per line unless needed to fit within the limit.
- **No magic trailing commas:** Omit trailing commas on single-line or
  bin-packed lists, tuples, dicts, and function calls so formatters do not
  expand them vertically.
- **Naming:** Follow PEP 8 (`snake_case` for functions, methods, and variables;
  `CamelCase` for classes; `UPPER_CASE` for constants; leading `_` for private
  helpers).
- **Docstrings:** Provide NumPy-style (`numpydoc`) docstrings for all public
  modules, classes, functions, and methods. Include short runnable `Examples`
  and Intersphinx cross-references where helpful.
- **Imports:** Group into `__future__`, stdlib, third-party, and local imports
  (PEP 8), cleanly packed; avoid `from module import *`.
- **In-code comments:** Keep concise in-code comments explaining non-trivial
  logic, invariants, or workarounds (the *why*, not the *what*), wrapped to
  79 characters.
- **Blank lines:** Follow PEP 8 spacing (two blank lines around top-level
  definitions, one between methods) and use single blank lines between logical
  code blocks inside functions to keep code readable.
- **Code quality checks:** During development, run `ruff`, `pylance`, and
  `pyright` to catch lint, type, and static-analysis issues early.

## Style Reference Examples

### Imports, Constants, and Class Docstring

```python
from __future__ import annotations

from pathlib import Path
import typing as _t

import numpy as np
from astropy import units as _u
from astropy.coordinates import SkyCoord

from ..logger import logger
from ..py_utils import (check_number, get_key_with_default,
                        indexed_array, string_fix)

__all__ = ['DEFAULT_GAIN', 'FrameCalibrator', 'calibrate_frames']

DEFAULT_GAIN = 1.45


class FrameCalibrator:
    """Apply bias subtraction and flat-field scaling to CCD frames.

    Parameters
    ----------
    bias, flat : `~numpy.ndarray`
        Master bias and normalized flat-field arrays matching frame shape.
    gain : float, optional
        Detector gain in electrons per ADU. Default is ``1.45``.

    Examples
    --------
    >>> cal = FrameCalibrator(np.zeros((4, 4)), np.ones((4, 4)))
    >>> out = cal.calibrate(np.full((4, 4), 10.0))
    """

    def __init__(self, bias: np.ndarray, flat: np.ndarray, gain: float = DEFAULT_GAIN,
                 read_noise: float = 3.2) -> None:
        self._bias = bias
        self._flat = flat
        self.gain = gain
        self.read_noise = read_noise
```

### Bin-Packed Signatures, Collections, and Logical Expressions

```python
    def calibrate(self, image: np.ndarray, sky: float = 0.0, clip_sigma: float = 5.0,
                  mask: np.ndarray | None = None) -> np.ndarray:
        """Calibrate an image and return the reduced array."""
        # Keep comments wrapped within 79 characters and use single quotes.
        params = {'gain': self.gain, 'read_noise': self.read_noise, 'clip': clip_sigma,
                  'sky': sky, 'unit': "adu's"}  # double quotes only for apostrophe
        filters = ['u', 'g', 'r', 'i', 'z', 'y', 'J', 'H', 'Ks']
        weights = [
            0.12, 0.45, 0.88, 1.02, 0.95, 0.64, 0.31, 0.18, 0.09, 0.04, 0.02, 0.01,
            0.15, 0.33, 0.71, 0.99, 0.84, 0.52, 0.27, 0.11, 0.05, 0.02, 0.01, 0.00
        ]

        # Guard against mismatched calibration frames before pixel arithmetic.
        valid = (
            (image > sky)
            and (self._flat.shape == image.shape)
            and (mask is None or not np.all(mask))
        )

        return _apply_calibration(image, self._bias, self._flat, params, filters,
                                  weights) if valid else image
```
