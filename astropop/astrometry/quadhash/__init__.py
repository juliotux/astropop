"""Geometric quad hashing, catalog indexing, verification, and plate solving."""

from .asterisms import HAS_C_EXT, compute_quad_code, extract_quads, flip_quad_codes
from .index import AstrometryNetIndex, CatalogIndex, IndexMetadata, read_index_metadata
from .index_builder import build_catalog_quads, build_index, build_index_from_sources, iter_catalog_quad_steps
from .solver import QuadHashSolver
from .store import IndexStore
from .verify import BayesianVerifier, VerificationResult

__all__ = [
    'IndexStore', 'HAS_C_EXT', 'AstrometryNetIndex', 'QuadHashSolver', 'BayesianVerifier', 'CatalogIndex',
    'IndexMetadata', 'VerificationResult', 'build_catalog_quads', 'build_index', 'build_index_from_sources',
    'compute_quad_code', 'extract_quads', 'flip_quad_codes', 'iter_catalog_quad_steps', 'read_index_metadata']
