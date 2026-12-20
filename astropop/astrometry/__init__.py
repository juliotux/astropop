# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""Process astrometry calibration using several algorithms."""

from . import core
from .astrometrynet import (AstrometricSolution, AstrometryNetUnsolvedField, AstrometryNetWrapper, create_xyls,
                            solve_astrometry_framedata, solve_astrometry_hdu, solve_astrometry_image,
                            solve_astrometry_xy)
from .coords_utils import guess_coordinates
from .core import (AstrometrySolution, BaseAstrometrySolver, BaseMatcher, CatalogMatchResult, RegistrationResult,
                   Transform2D, compute_wcs_residuals, fit_affine, fit_similarity, fit_sip_distortion, fit_tan_wcs,
                   gnomonic_deproject, gnomonic_project, match_catalog_position_magnitude, match_sources_catalog,
                   project_radec, propagate_proper_motion, query_astropop_catalog, radec_to_xyz, sip_to_tpv,
                   tangent_basis, tpv_to_sip, tweak_wcs, xyz_to_radec)
from .core.profiling import PerformanceProfile
from .manual_wcs import wcs_from_coords

__all__ = [
    'guess_coordinates', 'wcs_from_coords', 'AstrometricSolution', 'solve_astrometry_hdu', 'solve_astrometry_xy',
    'solve_astrometry_image', 'solve_astrometry_framedata', 'create_xyls', 'AstrometryNetUnsolvedField',
    'AstrometryNetWrapper', 'PerformanceProfile', 'AstrometrySolution', 'BaseAstrometrySolver', 'BaseMatcher',
    'CatalogMatchResult', 'RegistrationResult', 'Transform2D', 'compute_wcs_residuals', 'core', 'fit_affine',
    'fit_similarity', 'fit_sip_distortion', 'fit_tan_wcs', 'gnomonic_deproject', 'gnomonic_project',
    'match_catalog_position_magnitude', 'match_sources_catalog', 'project_radec', 'propagate_proper_motion',
    'query_astropop_catalog', 'radec_to_xyz', 'sip_to_tpv', 'tangent_basis', 'tpv_to_sip', 'tweak_wcs', 'xyz_to_radec']
