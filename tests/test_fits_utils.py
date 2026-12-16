# Licensed under a 3-clause BSD style license - see LICENSE.rst
# flake8: noqa: F403, F405

import pytest
from astropy.io import fits
from astropop.fits_utils import _fits_extensions, \
                                _fits_extensions_with_compress, \
                                imhdus, \
                                string_to_header_key
from astropop.testing import assert_equal


class Test_Fits_Utils():
    def test_all_exports_string_to_header_key(self):
        import astropop.fits_utils as fits_utils

        assert 'string_to_header_key' in fits_utils.__all__
        assert 'imhdus' in fits_utils.__all__

    def test_imhdus_excludes_streaming_hdu(self):
        assert fits.PrimaryHDU in imhdus
        assert fits.ImageHDU in imhdus
        assert fits.CompImageHDU in imhdus
        assert fits.StreamingHDU not in imhdus

    def test_fits_extensions_with_compress(self):
        expected = len(_fits_extensions) * 5  # raw + 4 compression suffixes
        assert_equal(len(_fits_extensions_with_compress), expected)
        assert_equal(len(set(_fits_extensions_with_compress)), expected)
        assert '.fits.gz' in _fits_extensions_with_compress
        assert '.fits.gz.zip' not in _fits_extensions_with_compress

    @pytest.mark.parametrize('string, expect', [('aaa', 'AAA'),
                                                ('AAA', 'AAA'),
                                                ('AaA', 'AAA'),
                                                ('AaAaAaAa', 'AAAAAAAA'),
                                                ('A1', 'A1'),
                                                ('A1a1A1a1', 'A1A1A1A1'),
                                                ('A1a1A1a1A1', 'A1a1A1a1A1'),
                                                ('with spa', 'with spa'),
                                                ('with space', 'with space'),
                                                ('With Space', 'With Space'),
                                                ('With-', 'WITH-'),  # dash allowed
                                                ('With_', 'WITH_'),  # underscore allowed
                                                ('With.', 'With.'),  # dot not allowed
                                                ('HIERARCH Remove', 'Remove')])
    def test_string_to_header_key(self, string, expect):
        res = string_to_header_key(string)
        assert_equal(res, expect)
