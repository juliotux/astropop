# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""Small live schema checks; catalog behavior is tested with mocks elsewhere.

Use numeric centers and bounded cone searches (at most five VizieR/SIMBAD rows
per query). Adapter setup supplies its actual column selection and fallback
routing, while post-query normalization is bypassed so dtype coercions cannot
hide a changed server schema. Mirror discovery runs once per service and is
shared across tests; no test-level reruns are used. Astroquery may also request
service metadata during client setup.
"""

from contextlib import contextmanager
import io
import socket
import ssl

import numpy as np
import pytest
import requests
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.io import votable
from astropy.table import Table
from astroquery.exceptions import RemoteServiceError
from astroquery.exceptions import TimeoutError as AstroqueryTimeoutError

try:
    from pyvo.dal.exceptions import DALQueryError, DALServiceError
except ImportError:
    DALQueryError = ()
    DALServiceError = ()

try:
    from urllib3.exceptions import HTTPError as Urllib3HTTPError
except ImportError:
    Urllib3HTTPError = ()

from astropop.catalogs import CATALOGS, GaiaDR3Catalog, SimbadCatalog, SurveyCatalog


pytestmark = pytest.mark.remote_data


class _SchemaChecks:
    _UNAVAILABLE_HTTP_STATUS = frozenset({404, 408, 429})
    _UNAVAILABLE_QUERY_MESSAGES = (
        'too busy',
        'no connection available',
        'temporarily unavailable',
        'service unavailable',
        'try later',
        'timeout',
        'timed out',
    )

    @staticmethod
    def _is_connection_error(exc):
        """Return True for network, timeout, or remote service availability errors."""
        seen = set()
        stack = [exc]
        while stack:
            current = stack.pop()
            if current is None or id(current) in seen:
                continue
            seen.add(id(current))

            if isinstance(current, (
                ConnectionError,
                TimeoutError,
                socket.gaierror,
                socket.herror,
                ssl.SSLError,
                requests.exceptions.ConnectionError,
                requests.exceptions.Timeout,
                requests.exceptions.ChunkedEncodingError,
                requests.exceptions.RetryError,
                Urllib3HTTPError,
                AstroqueryTimeoutError,
                RemoteServiceError,
            )):
                return True

            if isinstance(current, requests.exceptions.HTTPError):
                status = current.response.status_code if current.response is not None else None
                if status is None or status in _SchemaChecks._UNAVAILABLE_HTTP_STATUS or status >= 500:
                    return True

            if DALServiceError and isinstance(current, DALServiceError):
                code = getattr(current, 'code', None)
                if (code in (None, 0) or code in _SchemaChecks._UNAVAILABLE_HTTP_STATUS
                        or (isinstance(code, int) and code >= 500)):
                    return True

            if DALQueryError and isinstance(current, DALQueryError):
                msg = str(current).lower()
                if any(token in msg for token in _SchemaChecks._UNAVAILABLE_QUERY_MESSAGES):
                    return True

            stack.append(getattr(current, '__cause__', None))
            stack.append(getattr(current, '__context__', None))
            cause = getattr(current, 'cause', None)
            if isinstance(cause, BaseException):
                stack.append(cause)

        return False

    @staticmethod
    @contextmanager
    def _skip_on_connection_error(service):
        """Skip live conformance checks when the remote catalog cannot be reached."""
        try:
            yield
        except Exception as exc:
            if _SchemaChecks._is_connection_error(exc):
                pytest.skip(f'{service} unavailable: {type(exc).__name__}: {exc}')
            raise

    @staticmethod
    def column(table, name, kinds, unit=None):
        """Validate raw types, allowing missing measurements but not missing fields."""
        assert name in table.colnames, f'Missing server column: {name}'
        col = table[name]
        assert col.dtype.kind in kinds, f'{name}: unexpected dtype {col.dtype}'
        values = col.compressed() if hasattr(col, 'compressed') else np.asarray(col)
        if col.dtype.kind == 'O':
            assert all(isinstance(value, (str, bytes)) for value in values), name
        if unit is not None:
            assert col.unit is not None, f'{name}: missing unit'
            assert u.Unit(col.unit).is_equivalent(unit), f'{name}: unexpected unit {col.unit}'
        return col

    @staticmethod
    def query(catalog, client, row_limit=5):
        """One bounded query without Astropop's post-query normalization."""
        client.ROW_LIMIT = row_limit
        client.TIMEOUT = 30
        # The cache fixture disables caching; SIMBAD deprecated its cache argument.
        result = client.query_region(catalog.center, radius=catalog.radius)
        assert result is not None and len(result), 'Empty server response'
        table = result if isinstance(result, Table) else result[0]
        assert len(table) > 0, 'Choose a populated field for schema checks'
        assert len(table) <= row_limit
        return table


class Test_SimbadConformance(_SchemaChecks):
    def test_region_schema(self, monkeypatch):
        # Keep adapter field configuration; query once and inspect the raw response.
        monkeypatch.setattr(SimbadCatalog, '_do_query', lambda self: None)
        center = SkyCoord(101.287155, -16.7161158, unit='deg')
        with self._skip_on_connection_error('SIMBAD'):
            cat = SimbadCatalog(center, '30 arcsec', band=['B', 'V'])
            table = self.query(cat, cat._s)

        self.column(table, 'main_id', 'USO')
        for key in ('ra', 'dec'):
            self.column(table, key, 'f', u.deg)
        for key in ('pmra', 'pmdec'):
            self.column(table, key, 'f', u.mas / u.yr)
        for key in ('coo_bibcode', 'flux.filter', 'flux.bibcode'):
            self.column(table, key, 'USO')
        for key in ('flux', 'flux_err'):
            self.column(table, key, 'f')


class Test_GaiaDR3Conformance(_SchemaChecks):
    @pytest.mark.gaia_query
    def test_schema(self, monkeypatch):
        monkeypatch.setattr(GaiaDR3Catalog, '_do_query', lambda self: None)
        with self._skip_on_connection_error('Gaia DR3'):
            cat = GaiaDR3Catalog((2.716748, -54.290647), '30 arcsec', band='all')
            table, backend = cat._query_with_fallback()
            if backend.name == 'esa':
                table = cat._normalize_esa_table(table)
        assert len(table) > 0, 'Empty server response'

        for key in GaiaDR3Catalog._vizier_columns:
            assert key.lstrip('+') in table.colnames
        self.column(table, 'Source', 'iu')
        assert table['Source'].dtype.itemsize == 8
        for key in ('DR3Name', 'VarFlag'):
            self.column(table, key, 'USO')
        for key in ('RA_ICRS', 'DE_ICRS'):
            self.column(table, key, 'f', u.deg)
        for key in ('pmRA', 'pmDE'):
            self.column(table, key, 'f', u.mas / u.yr)
        for key in ('Plx', 'e_Plx'):
            self.column(table, key, 'f', u.mas)
        for key in ('RV', 'e_RV'):
            self.column(table, key, 'f', u.km / u.s)
        for band in ('G', 'BP', 'RP'):
            self.column(table, f'{band}mag', 'f', u.mag)
            self.column(table, f'e_{band}mag', 'f', u.mag)
        for key in ('NSS', 'Gal', 'QSO', 'Dup'):
            self.column(table, key, 'iub')


class Test_VizierConformance(_SchemaChecks):
    # One small search per working packaged adapter. VSX needs a variable-star field.
    catalogs = ('ucac4', 'ucac5', 'apass9', 'apass10', 'gsc242', 'vsx',
                'twomass', 'wise', 'allwise', 'tycho2', 'skymapper', 'denis',
                'ps1', 'gaia_syntphot', 'sdss16', 'hip')

    @pytest.mark.parametrize('name', catalogs)
    def test_catalog_schema(self, name, monkeypatch):
        monkeypatch.setattr(SurveyCatalog, '_do_query', lambda self: None)
        if name == 'vsx':
            center = (16.82589675, -72.46768171)
        elif name == 'denis':
            center = (2.633519, -54.280745)
        elif name in {'ps1', 'hip'}:
            center = (101.28715, -16.7161158)
        elif name == 'sdss16':
            center = (180.0, 20.0)
        else:
            center = (2.716748, -54.290647)
        radius = '1 deg' if name == 'hip' else '1 arcmin'
        with self._skip_on_connection_error(f'Catalog ({name})'):
            cat = CATALOGS[name](center, radius, band='all')
            table, backend = cat._query_with_fallback()
            table = cat._normalize_backend_table(table, backend)
        assert len(table) > 0, 'Choose a populated field for schema checks'
        aliases = cat.column_aliases

        def server_name(key):
            # Astroquery versions may retain punctuation or expose a parsed alias.
            original = next((old for old, alias in aliases.items() if alias == key), key)
            return original if original in table.colnames else key

        for col_name in (cat.ra_column, cat.dec_column):
            self.column(table, server_name(col_name), 'f', u.deg)
        if cat.pm_ra_column and cat.pm_dec_column:
            for col_name in (cat.pm_ra_column, cat.pm_dec_column):
                self.column(table, server_name(col_name), 'fiu', u.mas / u.yr)
        for key in cat.id_columns:
            kinds = ('iu' if name in {
                'ucac5', 'vsx', 'tycho2', 'skymapper',
                'ps1', 'gaia_syntphot', 'sdss16', 'hip'
            } else 'USO')
            self.column(table, server_name(key), kinds)
        # Some catalogs omit optional epoch columns; adapters accept that absence.
        for key in cat.epoch_columns:
            if server_name(key) in table.colnames:
                self.column(table, server_name(key), 'fiu')
        for band in cat.filters:
            mag = cat.mag_column.format(band=band)
            self.column(table, server_name(mag), 'fiu', u.mag)
            if cat.err_mag_column is not None:
                key = server_name(cat.err_mag_column.format(band=band))
                # Missing error columns are supported (e.g. UCAC5).
                if key in table.colnames:
                    self.column(table, key, 'fiu', u.mag)


class Test_AlternativeBackendsConformance(_SchemaChecks):
    def test_gsc242_stsci_schema(self):
        with self._skip_on_connection_error('STScI GSC2.4.2'):
            r = requests.get(
                'https://gsss.stsci.edu/webservices/vo/ConeSearch.aspx',
                params={'CAT': 'GSC242', 'RA': 2.716748, 'DEC': -54.290647,
                        'SR': 0.005},
                timeout=30,
            )
            r.raise_for_status()
            vo_tree = votable.parse(io.BytesIO(r.content), verify='ignore')
            table = vo_tree.get_first_table().to_table(use_names_over_ids=True)

        assert len(table) > 0
        self.column(table, 'hstID', 'USO')
        self.column(table, 'ra', 'f', u.deg)
        self.column(table, 'dec', 'f', u.deg)
        self.column(table, 'rapm', 'f', u.mas / u.yr)
        self.column(table, 'decpm', 'f', u.mas / u.yr)
        self.column(table, 'epoch', 'f', u.yr)
        self.column(table, 'VMag', 'f', u.mag)
        self.column(table, 'VMagErr', 'f', u.mag)

    def test_skymapper_tap_schema(self):
        query = (
            'SELECT TOP 5 object_id, smss_j, raj2000, dej2000, '
            'mean_epoch, flags, class_star, g_psf, e_g_psf FROM dr4.master '
            "WHERE 1=CONTAINS(POINT('ICRS', raj2000, dej2000), "
            "CIRCLE('ICRS', 2.716748, -54.290647, 0.0167))"
        )
        with self._skip_on_connection_error('ANU SkyMapper DR4 TAP'):
            r = requests.get(
                'https://api.skymapper.nci.org.au/public/tap/sync',
                params={'REQUEST': 'doQuery', 'LANG': 'ADQL',
                        'FORMAT': 'votable', 'QUERY': query},
                timeout=30,
            )
            r.raise_for_status()
            vo_tree = votable.parse(io.BytesIO(r.content), verify='ignore')
            table = vo_tree.get_first_table().to_table(use_names_over_ids=True)

        assert len(table) > 0
        self.column(table, 'object_id', 'iu')
        self.column(table, 'smss_j', 'USO')
        self.column(table, 'raj2000', 'f', u.deg)
        self.column(table, 'dej2000', 'f', u.deg)
        self.column(table, 'mean_epoch', 'f', u.d)
        self.column(table, 'g_psf', 'f', u.mag)
        self.column(table, 'e_g_psf', 'f', u.mag)

    def test_ps1_mast_schema(self):
        with self._skip_on_connection_error('STScI MAST PS1'):
            r = requests.get(
                'https://catalogs.mast.stsci.edu/api/v0.1/panstarrs/dr1/mean.csv',
                params={'ra': 101.28715, 'dec': -16.7161158, 'radius': 0.0167,
                        'pagesize': 5,
                        'columns': '[objID,raMean,decMean,epochMean,'
                                   'gMeanPSFMag,gMeanPSFMagErr]'},
                timeout=30,
            )
            r.raise_for_status()
            table = Table.read(io.BytesIO(r.content), format='ascii.csv')

        assert len(table) > 0
        self.column(table, 'objID', 'iu')
        self.column(table, 'raMean', 'f')
        self.column(table, 'decMean', 'f')
        self.column(table, 'epochMean', 'f')
        self.column(table, 'gMeanPSFMag', 'f')
        self.column(table, 'gMeanPSFMagErr', 'f')

    @pytest.mark.gaia_query
    def test_gaia_syntphot_esa_schema(self):
        query = (
            'SELECT TOP 5 g.source_id, g.ra, g.dec, s.c_star, '
            's.v_jkc_mag, s.y_ps1_mag '
            'FROM gaiadr3.gaia_source AS g '
            'JOIN gaiadr3.synthetic_photometry_gspc AS s USING(source_id) '
            "WHERE 1=CONTAINS(POINT('ICRS', g.ra, g.dec), "
            "CIRCLE('ICRS', 2.716748, -54.290647, 0.05))"
        )
        with self._skip_on_connection_error('ESA Gaia TAP'):
            r = requests.get(
                'https://gea.esac.esa.int/tap-server/tap/sync',
                params={'REQUEST': 'doQuery', 'LANG': 'ADQL',
                        'FORMAT': 'votable', 'QUERY': query},
                timeout=30,
            )
            r.raise_for_status()
            vo_tree = votable.parse(io.BytesIO(r.content), verify='ignore')
            table = vo_tree.get_first_table().to_table(use_names_over_ids=True)

        assert len(table) > 0
        self.column(table, 'source_id', 'iu')
        self.column(table, 'ra', 'f', u.deg)
        self.column(table, 'dec', 'f', u.deg)
        self.column(table, 'c_star', 'f')
        self.column(table, 'v_jkc_mag', 'f', u.mag)
        self.column(table, 'y_ps1_mag', 'f', u.mag)

    @pytest.mark.gaia_query
    def test_gaia_dr3_esa_schema(self):
        query = (
            'SELECT TOP 5 source_id, designation, ra, dec, pmra, pmdec, '
            'parallax, parallax_error, radial_velocity, radial_velocity_error, '
            'phot_variable_flag, non_single_star, in_galaxy_candidates, '
            'in_qso_candidates, duplicated_source, '
            'phot_g_mean_mag, phot_g_mean_flux_over_error '
            'FROM gaiadr3.gaia_source '
            "WHERE 1=CONTAINS(POINT('ICRS', ra, dec), "
            "CIRCLE('ICRS', 2.716748, -54.290647, 0.01))"
        )
        with self._skip_on_connection_error('ESA Gaia TAP (DR3)'):
            r = requests.get(
                'https://gea.esac.esa.int/tap-server/tap/sync',
                params={'REQUEST': 'doQuery', 'LANG': 'ADQL',
                        'FORMAT': 'votable', 'QUERY': query},
                timeout=30,
            )
            r.raise_for_status()
            vo_tree = votable.parse(io.BytesIO(r.content), verify='ignore')
            table = vo_tree.get_first_table().to_table(use_names_over_ids=True)

        assert len(table) > 0
        self.column(table, 'source_id', 'iu')
        self.column(table, 'designation', 'USO')
        self.column(table, 'ra', 'f', u.deg)
        self.column(table, 'dec', 'f', u.deg)
        self.column(table, 'phot_g_mean_mag', 'f', u.mag)
        self.column(table, 'phot_g_mean_flux_over_error', 'f')

    def test_apass9_esa_schema(self):
        query = (
            'SELECT TOP 5 raj2000, dej2000, bmag, e_bmag, vmag, e_vmag, '
            'g_mag, e_g_mag FROM external.apassdr9 '
            "WHERE 1=CONTAINS(POINT('ICRS', raj2000, dej2000), "
            "CIRCLE('ICRS', 2.716748, -54.290647, 0.05))"
        )
        with self._skip_on_connection_error('ESA Gaia TAP (APASS9)'):
            r = requests.get(
                'https://gea.esac.esa.int/tap-server/tap/sync',
                params={'REQUEST': 'doQuery', 'LANG': 'ADQL',
                        'FORMAT': 'votable', 'QUERY': query},
                timeout=30,
            )
            r.raise_for_status()
            vo_tree = votable.parse(io.BytesIO(r.content), verify='ignore')
            table = vo_tree.get_first_table().to_table(use_names_over_ids=True)

        assert len(table) > 0
        self.column(table, 'raj2000', 'f', u.deg)
        self.column(table, 'dej2000', 'f', u.deg)
        self.column(table, 'vmag', 'f', u.mag)
        self.column(table, 'e_vmag', 'f', u.mag)

    def test_tycho2_esa_schema(self):
        query = (
            'SELECT TOP 5 tyc1, tyc2, tyc3, ra_mdeg, de_mdeg, '
            'pm_ra, pm_de, bt_mag, e_bt_mag, vt_mag, e_vt_mag '
            'FROM public.tycho2 '
            "WHERE 1=CONTAINS(POINT('ICRS', ra, dec), "
            "CIRCLE('ICRS', 2.716748, -54.290647, 0.2))"
        )
        with self._skip_on_connection_error('ESA Gaia TAP (Tycho-2)'):
            r = requests.get(
                'https://gea.esac.esa.int/tap-server/tap/sync',
                params={'REQUEST': 'doQuery', 'LANG': 'ADQL',
                        'FORMAT': 'votable', 'QUERY': query},
                timeout=30,
            )
            r.raise_for_status()
            vo_tree = votable.parse(io.BytesIO(r.content), verify='ignore')
            table = vo_tree.get_first_table().to_table(use_names_over_ids=True)

        assert len(table) > 0
        self.column(table, 'tyc1', 'USOi')
        self.column(table, 'ra_mdeg', 'f', u.deg)
        self.column(table, 'pm_ra', 'f', u.mas / u.yr)
        self.column(table, 'vt_mag', 'f', u.mag)

    def test_hip_esa_schema(self):
        query = (
            'SELECT TOP 5 hip, ra_rad, de_rad, pm_ra, pm_de, '
            'plx, e_plx, hp_mag, e_hp_mag '
            'FROM public.hipparcos_newreduction '
            "WHERE 1=CONTAINS(POINT('ICRS', ra, dec), "
            "CIRCLE('ICRS', 101.28715, -16.7161158, 1.0))"
        )
        with self._skip_on_connection_error('ESA Gaia TAP (Hipparcos-2)'):
            r = requests.get(
                'https://gea.esac.esa.int/tap-server/tap/sync',
                params={'REQUEST': 'doQuery', 'LANG': 'ADQL',
                        'FORMAT': 'votable', 'QUERY': query},
                timeout=30,
            )
            r.raise_for_status()
            vo_tree = votable.parse(io.BytesIO(r.content), verify='ignore')
            table = vo_tree.get_first_table().to_table(use_names_over_ids=True)

        assert len(table) > 0
        self.column(table, 'hip', 'iu')
        self.column(table, 'ra_rad', 'f', u.rad)
        self.column(table, 'de_rad', 'f', u.rad)
        self.column(table, 'hp_mag', 'f', u.mag)

    def test_twomass_irsa_schema(self):
        query = (
            'SELECT TOP 5 designation, ra, dec, jdate, j_m, j_msigcom '
            'FROM fp_psc '
            "WHERE 1=CONTAINS(POINT('ICRS', ra, dec), "
            "CIRCLE('ICRS', 2.716748, -54.290647, 0.02))"
        )
        with self._skip_on_connection_error('IRSA 2MASS TAP'):
            r = requests.get(
                'https://irsa.ipac.caltech.edu/TAP/sync',
                params={'REQUEST': 'doQuery', 'LANG': 'ADQL',
                        'FORMAT': 'votable', 'QUERY': query},
                timeout=30,
            )
            r.raise_for_status()
            vo_tree = votable.parse(io.BytesIO(r.content), verify='ignore')
            table = vo_tree.get_first_table().to_table(use_names_over_ids=True)

        assert len(table) > 0
        self.column(table, 'designation', 'USO')
        self.column(table, 'ra', 'f', u.deg)
        self.column(table, 'dec', 'f', u.deg)
        self.column(table, 'j_m', 'f', u.mag)
        self.column(table, 'jdate', 'f', u.d)

    def test_allwise_and_wise_irsa_schema(self):
        query = (
            'SELECT TOP 5 designation, ra, dec, pmra, pmdec, '
            'w1mpro, w1sigmpro FROM allwise_p3as_psd '
            "WHERE 1=CONTAINS(POINT('ICRS', ra, dec), "
            "CIRCLE('ICRS', 2.716748, -54.290647, 0.02))"
        )
        with self._skip_on_connection_error('IRSA AllWISE TAP'):
            r = requests.get(
                'https://irsa.ipac.caltech.edu/TAP/sync',
                params={'REQUEST': 'doQuery', 'LANG': 'ADQL',
                        'FORMAT': 'votable', 'QUERY': query},
                timeout=30,
            )
            r.raise_for_status()
            vo_tree = votable.parse(io.BytesIO(r.content), verify='ignore')
            table = vo_tree.get_first_table().to_table(use_names_over_ids=True)

        assert len(table) > 0
        self.column(table, 'designation', 'USO')
        self.column(table, 'ra', 'f', u.deg)
        self.column(table, 'pmra', 'fiu', u.mas / u.yr)
        self.column(table, 'w1mpro', 'f', u.mag)

    def test_ucac4_and_ucac5_gavo_schema(self):
        queries = (
            (
                'GAVO UCAC4 TAP',
                'SELECT TOP 5 ucacid, raj2000, dej2000, pmra, pmde, '
                'magv, sigmagv FROM ucac4.main '
                "WHERE 1=CONTAINS(POINT('ICRS', raj2000, dej2000), "
                "CIRCLE('ICRS', 2.716748, -54.290647, 0.05))",
                # ADQL ignores case; raw VOTable names preserve it.
                (('ucacid', 'USO', None), ('raj2000', 'f', u.deg),
                 ('pmra', 'f', u.deg / u.yr), ('magV', 'f', u.mag),
                 ('sigmagV', 'f', u.mag)),
            ),
            (
                'GAVO UCAC5 TAP',
                'SELECT TOP 5 source_id, ra, dec, pmra, pmde, gmag '
                'FROM ucac5.main '
                "WHERE 1=CONTAINS(POINT('ICRS', ra, dec), "
                "CIRCLE('ICRS', 2.716748, -54.290647, 0.05))",
                (('source_id', 'iu', None), ('ra', 'f', u.deg),
                 ('pmra', 'f', u.deg / u.yr), ('gmag', 'f', u.mag)),
            ),
            (
                'GAVO APASS DR10 TAP',
                'SELECT TOP 5 id, ra, dec, mag_b, err_mag_b, mag_v, err_mag_v '
                'FROM apass.dr10 '
                "WHERE 1=CONTAINS(POINT('ICRS', ra, dec), "
                "CIRCLE('ICRS', 2.716748, -54.290647, 0.05))",
                (('id', 'USO', None), ('ra', 'f', None), ('dec', 'f', None),
                 ('mag_b', 'f', u.mag), ('err_mag_b', 'f', u.mag),
                 ('mag_v', 'f', u.mag), ('err_mag_v', 'f', u.mag)),
            ),
        )
        for label, query, expected in queries:
            with self._skip_on_connection_error(label):
                r = requests.get(
                    'https://dc.g-vo.org/tap/sync',
                    params={'REQUEST': 'doQuery', 'LANG': 'ADQL',
                            'FORMAT': 'votable', 'QUERY': query},
                    timeout=30,
                )
                r.raise_for_status()
                vo_tree = votable.parse(io.BytesIO(r.content), verify='ignore')
                table = vo_tree.get_first_table().to_table(use_names_over_ids=True)
            assert len(table) > 0
            for col, kind, unit in expected:
                self.column(table, col, kind, unit)

    def test_sdss16_skyserver_schema(self):
        sql = (
            'SELECT TOP 5 p.objID, p.ra, p.dec, p.mjd, p.mode, '
            'p.type AS class, p.clean, p.flags, p.psfMag_g, p.psfMagErr_g '
            'FROM PhotoPrimary AS p '
            'JOIN dbo.fGetNearbyObjEq(180.0, 20.0, 1.0) AS n ON p.objID = n.objID'
        )
        with self._skip_on_connection_error('SDSS DR16 SkyServer'):
            r = requests.get(
                'https://skyserver.sdss.org/dr16/SkyServerWS/SearchTools/SqlSearch',
                params={'cmd': sql, 'format': 'csv'},
                timeout=30,
            )
            r.raise_for_status()
            lines = [ln for ln in r.text.splitlines()
                     if ln.strip() and not ln.startswith('#')]
            table = Table.read(io.BytesIO('\n'.join(lines).encode('utf-8')),
                               format='ascii.csv')
        assert len(table) > 0
        self.column(table, 'objID', 'iu')
        self.column(table, 'ra', 'f')
        self.column(table, 'dec', 'f')
        self.column(table, 'psfMag_g', 'f')

    def test_apass10_gavo_scs_schema(self):
        with self._skip_on_connection_error('GAVO APASS DR10 ConeSearch'):
            r = requests.get(
                'https://dc.g-vo.org/apass/q/cone/scs.xml',
                params={'RA': 2.716748, 'DEC': -54.290647, 'SR': 0.05},
                timeout=30,
            )
            r.raise_for_status()
            vo_tree = votable.parse(io.BytesIO(r.content), verify='ignore')
            table = vo_tree.get_first_table().to_table(use_names_over_ids=True)

        assert len(table) > 0
        self.column(table, 'id', 'USO')
        self.column(table, 'ra', 'f')
        self.column(table, 'dec', 'f')
        self.column(table, 'mag_b', 'f', u.mag)
        self.column(table, 'mag_v', 'f', u.mag)
        self.column(table, 'mag_z_s', 'f', u.mag)
