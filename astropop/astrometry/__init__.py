# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""Solve astrometric fields with a local catalog, a template or Astrometry.net."""

from .astrometrynet import AstrometryNetWrapper
from .logpolar import LogPolarSolver
from .matchers import TemplateWCSSolver
from .quadhash import QuadHashSolver

__all__ = ['AstrometryNetWrapper', 'LogPolarSolver', 'QuadHashSolver', 'TemplateWCSSolver']
