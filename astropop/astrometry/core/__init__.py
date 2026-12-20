"""Core Astropop astronomy primitives shared by all solvers and matchers."""

from .catalog_match import CatalogMatchResult, match_catalog_position_magnitude, match_sources_catalog
from .catalogs import extract_nominal_magnitudes, query_astropop_catalog
from .geometry import (Transform2D, fit_affine, fit_similarity, gnomonic_deproject, gnomonic_project, project_radec,
                       propagate_proper_motion, radec_to_xyz, tangent_basis, xyz_to_radec)
from .types import AstrometrySolution, BaseAstrometrySolver, BaseMatcher, RegistrationResult
from .wcs import compute_wcs_residuals, fit_sip_distortion, fit_tan_wcs, sip_to_tpv, tpv_to_sip, tweak_wcs

__all__ = [
    'AstrometrySolution', 'BaseAstrometrySolver', 'BaseMatcher', 'CatalogMatchResult', 'RegistrationResult',
    'Transform2D', 'compute_wcs_residuals', 'extract_nominal_magnitudes', 'fit_affine', 'fit_similarity',
    'fit_sip_distortion', 'fit_tan_wcs', 'gnomonic_deproject', 'gnomonic_project', 'match_catalog_position_magnitude',
    'match_sources_catalog', 'project_radec', 'propagate_proper_motion', 'query_astropop_catalog', 'radec_to_xyz',
    'sip_to_tpv', 'tangent_basis', 'tpv_to_sip', 'tweak_wcs', 'xyz_to_radec']
