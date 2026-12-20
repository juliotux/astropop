# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""Process astrometry calibration using several algorithms."""

from . import core, logpolar, photometry, quadhash, registration
from .association import MatchCalibration, local_magnitude_pdf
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
from .identification import (FieldCalibration, SourceIdentification, calibrate_catalog_field, identify_catalog_sources,
                             identify_sources_catalog)
from .logpolar import (LogPolarFrameInput, LogPolarFrameSolution, LogPolarMatcher, LogPolarSolution, LogPolarSolver,
                       PreparedCatalog, SkyValidation, validate_wcs)
from .manual_wcs import wcs_from_coords
from .photometry import (CalibratedFluxes, CalibratedMagnitudes, PhotometricCalibration, fit_photometry, fit_zero_point,
                         instrumental_magnitude)
from .quadhash import (HAS_C_EXT, AstrometryNetIndex, BayesianVerifier, CatalogIndex, IndexMetadata, QuadHashSolver,
                       VerificationResult, build_catalog_quads, build_index, build_index_from_sources,
                       compute_quad_code, extract_quads, flip_quad_codes, iter_catalog_quad_steps, read_index_metadata)
from .quadhash.store import IndexStore
from .registration import (PairHistogramMatcher, QuadHashMatcher, TemplateWCSSolver, find_transform, register_image,
                           register_sources)

__all__ = [
    'guess_coordinates', 'wcs_from_coords', 'AstrometricSolution', 'solve_astrometry_hdu', 'solve_astrometry_xy',
    'solve_astrometry_image', 'solve_astrometry_framedata', 'create_xyls', 'AstrometryNetUnsolvedField',
    'AstrometryNetWrapper', 'MatchCalibration', 'local_magnitude_pdf', 'PreparedCatalog', 'SkyValidation',
    'validate_wcs', 'IndexStore', 'PerformanceProfile', 'FieldCalibration', 'SourceIdentification',
    'calibrate_catalog_field', 'identify_catalog_sources', 'identify_sources_catalog', 'CalibratedFluxes',
    'CalibratedMagnitudes', 'PhotometricCalibration', 'fit_photometry', 'fit_zero_point', 'instrumental_magnitude',
    'photometry', 'HAS_C_EXT', 'AstrometryNetIndex', 'QuadHashSolver', 'AstrometrySolution', 'BaseAstrometrySolver',
    'BaseMatcher', 'BayesianVerifier', 'CatalogIndex', 'CatalogMatchResult', 'IndexMetadata', 'PairHistogramMatcher',
    'QuadHashMatcher', 'RegistrationResult', 'LogPolarFrameInput', 'LogPolarFrameSolution', 'LogPolarMatcher',
    'LogPolarSolution', 'LogPolarSolver', 'TemplateWCSSolver', 'Transform2D', 'VerificationResult', 'quadhash',
    'build_catalog_quads', 'build_index', 'build_index_from_sources', 'compute_quad_code', 'compute_wcs_residuals',
    'core', 'extract_quads', 'find_transform', 'fit_affine', 'fit_similarity', 'fit_sip_distortion', 'fit_tan_wcs',
    'flip_quad_codes', 'gnomonic_deproject', 'gnomonic_project', 'iter_catalog_quad_steps',
    'match_catalog_position_magnitude', 'match_sources_catalog', 'project_radec', 'propagate_proper_motion',
    'query_astropop_catalog', 'radec_to_xyz', 'read_index_metadata', 'register_image', 'register_sources',
    'registration', 'logpolar', 'sip_to_tpv', 'tangent_basis', 'tpv_to_sip', 'tweak_wcs', 'xyz_to_radec']
