# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""Utils to handle FITS files."""

from astropy.io import fits


__all__ = ['imhdus']


_fits_extensions = ['.fits', '.fts', '.fit', '.fz']
_fits_compression = ['.gz', '.zip', '.bz2', '.Z']
_fits_extensions_with_compress = _fits_extensions.copy()

for k in _fits_compression:
    _fits_extensions_with_compress.extend(
        [i+k for i in _fits_extensions_with_compress]
    )


imhdus = (fits.ImageHDU, fits.PrimaryHDU, fits.CompImageHDU,
          fits.StreamingHDU)


def string_to_header_key(string: str) -> str:
    """Convert a string to a header key following FITS standard.

    Standard FITS keywords (up to eight characters matching the FITS keyword
    character set) are uppercased. Leading ``'HIERARCH '`` prefixes are
    stripped case-insensitively; other strings are returned unchanged so
    Astropy can format them as HIERARCH cards when needed.

    Parameters
    ----------
    string
        String to convert to header key.

    Returns
    -------
    key
        Normalized FITS keyword string.

    Examples
    --------
    >>> from astropop.fits_utils import string_to_header_key
    >>> print(string_to_header_key('exptime'))
    EXPTIME
    >>> print(string_to_header_key('HIERARCH astropop example'))
    astropop example
    """
    # for non hierarch keys, we will use normalized keywords (uppercase)
    if fits.Card._keywd_FSC_RE.match(string.upper()) and len(string) <= 8:
        string = string.upper()
        return string

    # these cases should go to hierarch
    if string.casefold().startswith('hierarch '):
        string = string[9:]
    return string
