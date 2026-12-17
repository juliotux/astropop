# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""Small live schema checks; catalog behavior is tested with mocks elsewhere.

Use numeric centers and at most five rows per cone search. Adapter setup supplies
its actual column selection, but normalization is bypassed so dtype coercions
cannot hide a changed server schema. Mirror discovery runs once per service
and is shared across tests; no automatic reruns are used. Astroquery may also
request service metadata during client setup.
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

from astropop.catalogs import vizier
from astropop.catalogs.gaia import GaiaDR3SourcesCatalog
from astropop.catalogs.simbad import SimbadSourcesCatalog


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
    def _extract_empty_vizier_schema(response):
        """Extract a 0-row schema table from an empty VizieR VOTable or report errors."""
        content = getattr(response, 'content', b'') or b''
        if not content.lstrip().startswith(b'<'):
            raise AssertionError('Empty server response')

        vo_tree = votable.parse(io.BytesIO(content), verify='ignore')
        infos = list(vo_tree.infos)
        for resource in vo_tree.resources:
            infos.extend(resource.infos)

        transient_tokens = (
            '(pipe)', 'interrupted', 'too busy', 'unavailable',
            'timeout', 'timed out', 'try later',
        )
        for info in infos:
            is_error = (
                info.name == 'Error'
                or (info.name == 'QUERY_STATUS'
                    and str(info.value).strip().upper() == 'ERROR')
            )
            if is_error:
                msg = f'{info.value or ""} {info.content or ""}'.strip()
                if any(tok in msg.lower() for tok in transient_tokens):
                    raise ConnectionError(f'VizieR query interrupted: {msg}')
                raise AssertionError(f'VizieR query error: {msg}')

        tables = [t.to_table(use_names_over_ids=True)
                  for t in vo_tree.iter_tables()]
        assert len(tables) > 0, 'Empty server response'
        return tables[0]

    @staticmethod
    def query(catalog, client, row_limit=5):
        """One bounded search without Astropop's retry/normalization path."""
        client.ROW_LIMIT = row_limit
        client.TIMEOUT = 30
        if hasattr(client, 'VIZIER_SERVER') and hasattr(client, 'query_region_async'):
            orig_payload = getattr(client, '_args_to_payload', None)
            if callable(orig_payload):
                def _full_votable_payload(*args, **kwargs):
                    payload = orig_payload(*args, **kwargs)
                    return '\n'.join(
                        line for line in payload.splitlines()
                        if line != '-out.form=mini'
                    )

                client._args_to_payload = _full_votable_payload
            try:
                response = client.query_region_async(catalog.center,
                                                     radius=catalog.radius)
            finally:
                if callable(orig_payload):
                    client._args_to_payload = orig_payload
            if hasattr(response, 'raise_for_status'):
                response.raise_for_status()
            result = client._parse_result(response)
            if result is not None and len(result):
                table = result if isinstance(result, Table) else result[0]
                assert len(table) > 0, 'Choose a populated field for schema checks'
                assert len(table) <= row_limit
                return table
            return _SchemaChecks._extract_empty_vizier_schema(response)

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
        monkeypatch.setattr(SimbadSourcesCatalog, '_do_query', lambda self: None)
        center = SkyCoord(101.287155, -16.7161158, unit='deg')
        with self._skip_on_connection_error('SIMBAD'):
            cat = SimbadSourcesCatalog(center, '30 arcsec', band=['B', 'V'])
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
        monkeypatch.setattr(GaiaDR3SourcesCatalog, '_do_query', lambda self: None)
        with self._skip_on_connection_error('Gaia DR3 (VizieR)'):
            cat = GaiaDR3SourcesCatalog((2.716748, -54.290647), '30 arcsec', band='all')
            table = self.query(cat, cat._v)

        for key in GaiaDR3SourcesCatalog._columns:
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
        if len(table) == 0:
            pytest.skip('Gaia DR3 (VizieR): server returned valid schema with 0 rows')


class Test_VizierConformance(_SchemaChecks):
    # One small search per working packaged adapter. VSX needs a variable-star field.
    catalogs = ('ucac4', 'ucac5', 'apass9', 'gsc242', 'vsx', 'twomass',
                'wise', 'allwise', 'tycho2', 'skymapper', 'denis',
                'ps1', 'gaia_syntphot', 'sdss16', 'hip')

    @pytest.mark.parametrize('name', catalogs)
    def test_catalog_schema(self, name, monkeypatch):
        monkeypatch.setattr(vizier.VizierSourcesCatalog, '_do_query', lambda self: None)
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
        with self._skip_on_connection_error(f'VizieR ({name})'):
            cat = getattr(vizier, name)(center, radius, band='all')
            table = self.query(cat, cat._v)
        conf = cat._conf
        aliases = conf.get('column_aliases', {})

        def server_name(key):
            # Astroquery versions may retain punctuation or expose a parsed alias.
            original = next((old for old, alias in aliases.items() if alias == key), key)
            return original if original in table.colnames else key

        for key in ('ra_column', 'dec_column'):
            self.column(table, server_name(conf['coordinates'][key]), 'f', u.deg)
        for key in ('pm_ra_column', 'pm_dec_column'):
            if key in conf['coordinates']:
                self.column(table, server_name(conf['coordinates'][key]), 'fiu', u.mas / u.yr)
        ids = (conf.get('ids') or {}).get('column')
        if ids is not None:
            for key in np.atleast_1d(ids):
                kinds = ('iu' if name in {
                    'ucac5', 'vsx', 'tycho2', 'skymapper',
                    'ps1', 'gaia_syntphot', 'sdss16', 'hip'
                } else 'USO')
                self.column(table, server_name(key), kinds)
        epoch = conf.get('epoch') or {}
        # Some catalogs omit optional epoch columns; adapters accept that absence.
        for key in np.atleast_1d(epoch.get('column', [])):
            if server_name(key) in table.colnames:
                self.column(table, server_name(key), 'fiu')
        for band in cat.filters:
            mag = conf['magnitudes']['mag_column'].format(band=band)
            self.column(table, server_name(mag), 'fiu', u.mag)
            error = conf['magnitudes'].get('err_mag_column')
            if error is not None:
                key = server_name(error.format(band=band))
                # Missing error columns are supported (e.g. UCAC5).
                if key in table.colnames:
                    self.column(table, key, 'fiu', u.mag)
        if len(table) == 0:
            pytest.skip(f'VizieR ({name}): server returned valid schema with 0 rows')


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
