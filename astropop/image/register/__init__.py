# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""Estimate and apply relative transformations of astronomical images."""

from __future__ import annotations

from .result import RegistrationResult
from .base import _BaseRegister as _BaseRegister
from .sources import _SourceRegister as _SourceRegister
from .asterism import AsterismRegister
from .cross_correlation import CrossCorrelationRegister
from .delaunay import DelaunayRegister
from .small_offset import SmallOffsetRegister
from .source_matching import SourceMatchingRegister
from .utils import compute_shift_list, register_framedata_list

__all__ = ['RegistrationResult', 'CrossCorrelationRegister', 'AsterismRegister', 'SourceMatchingRegister',
           'DelaunayRegister', 'SmallOffsetRegister', 'register_framedata_list', 'compute_shift_list']
