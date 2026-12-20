"""Check catalog row permutation and the single-aperture batch boundary."""

import numpy as np

from astropop.astrometry.identification import identify_catalog_sources


def test_permuted_catalog_retains_original_row_indices():
    ra = np.linspace(0, 0.1, 40)
    mag = np.linspace(10, 18, 40)
    perm = np.random.default_rng(65).permutation(len(ra))
    result = identify_catalog_sources(ra, np.zeros_like(ra), ra[perm], np.zeros_like(ra), obs_mag=mag,
                                      ref_mag=mag[perm], obs_mag_err=np.full_like(ra, 0.01),
                                      ref_mag_err=np.full_like(ra, 0.01), zero_point=0)
    np.testing.assert_array_equal(result.ref_indices, np.argsort(perm))


def test_single_oversized_aperture():
    n = 65538
    result = identify_catalog_sources([10.0], [0.0], np.full(n, 10.0), np.zeros(n), obs_mag=[14.0], obs_mag_err=[0.02],
                                      ref_mag=np.r_[np.full(n - 1, 18.0), 14.0], ref_mag_err=np.full(n, 0.02),
                                      zero_point=0, background_density_arcsec2=0.001)
    assert result.candidate_count[0] == n
    assert result.ref_indices[0] == n - 1
