# Licensed under a 3-clause BSD style license - see LICENSE.rst
# flake8: noqa: F403, F405
"""Catalog behavior tests using recorded HTTP responses and mocked tables.

Even --remote-data=any uses playback unless --record-catalogs is explicitly set.
Small live schema checks belong in test_catalogs_online_conformance.py.
"""

import pytest
import numpy as np
from astropy.table import Table, MaskedColumn
from astropy.coordinates import SkyCoord, Angle
from astropy import units as u
from astropy.time import Time
from astroquery.exceptions import NoResultsWarning
from astroquery.utils import TableList
from erfa import ErfaWarning
import astropop.catalogs as catalogs
from astropop.catalogs.simbad import SimbadCatalog, simbad_query_id, \
                                      _normalize_tap_result
from astropop.catalogs import EmptyCatalogError, SurveyCatalog
from astropop.catalogs.gaia import GaiaDR3Catalog, gaiadr3
from astropop.catalogs._online_tools import _timeout_retry, \
                                            _fix_query_table, \
                                            get_center_radius, \
                                            astroquery_radius, \
                                            astroquery_skycoord, \
                                            astroquery_query
from astropop.catalogs._sources_catalog import _OnlineSourcesCatalog, \
                                               SourcesCatalog
from astropop.math import QFloat

from astropop.testing import *


sources = Table({'id': ['id1', 'id2', 'id3', 'id4'],
                 'ra': [2.44644404, 0.52522258, 0.64638169, 4.16520547],
                 'dec': [4.92305031, 3.65404807, 4.50588171, 3.80703142],
                 'pm_ra': [278.6, 114.3, 8.6, 270.1],
                 'pm_dec': [25.7, 202.6, 122.3, 256.3],
                 'mag': [2.16, 3.00, 3.55, 4.81],
                 'mag_error': [0.01, 0.02, 0.01, 0.03]})


class DummySourcesCatalog(_OnlineSourcesCatalog):
    _available_filters = ['A', 'B']

    def _setup_catalog(self):
        return

    def _do_query(self):
        self._query = Table(sources)
        mag = {'A': QFloat(sources['mag'], uncertainty=sources['mag_error'],
                           unit='mag'),
               'B': QFloat(sources['mag'], uncertainty=sources['mag_error'],
                           unit='mag')}
        obj_mag = None
        for i in self.filters:
            if obj_mag is None:
                obj_mag = {}
            obj_mag[i] = mag[i]
        SourcesCatalog.__init__(self, ra=sources['ra'],
                                dec=sources['dec'], unit='degree',
                                pm_ra_cosdec=sources['pm_ra']*u.Unit('mas/year'),
                                pm_dec=sources['pm_dec']*u.Unit('mas/year'),
                                frame='icrs', obstime='J2005.0',
                                ids=sources['id'], mag=mag)


sirius_coords = ["Sirius", "06h45m09s -16d42m58s", [101.28715, -16.7161158],
                 np.array([101.28715, -16.7161158]), (101.28715, -16.7161158),
                 SkyCoord(101.28715, -16.7161158, unit=('degree', 'degree'))]
hd674_coords = ["HD 674", "00h10m52s -54d17m26s", [2.716748, -54.290647],
                np.array([2.716748, -54.290647]), (2.716748, -54.290647),
                SkyCoord(2.716748, -54.290647, unit='degree')]
search_radius = ['0.1d', 0.1, Angle('0.1d')]


class Test_OnlineTools:
    def test_timeout_retry_error(self, monkeypatch):
        import time

        delays = []
        calls = 0
        monkeypatch.setattr(time, 'sleep', delays.append)

        def _only_fail(*args, **kwargs):
            nonlocal calls
            calls += 1
            assert_equal(len(args), 1)
            assert_equal(args[0], 1)
            assert_equal(len(kwargs), 1)
            assert_equal(kwargs['test'], 2)
            raise TimeoutError

        with pytest.raises(TimeoutError, match='TimeOut obtained in'):
            _timeout_retry(_only_fail, 1, test=2)
        assert_equal(calls, 11)
        assert_equal(len(delays), 10)
        with pytest.raises(ValueError, match='max_retries'):
            _timeout_retry(_only_fail, max_retries=-1)

    def test_timeout_retry_pass(self, monkeypatch):
        import time

        delays = []
        monkeypatch.setattr(time, 'sleep', delays.append)
        i = 0

        def _only_fail(*args, **kwargs):
            nonlocal i
            assert_equal(len(args), 1)
            assert_equal(args[0], 1)
            assert_equal(len(kwargs), 1)
            assert_equal(kwargs['test'], 2)
            if i < 5:
                i += 1
                raise TimeoutError
            return i

        res = _timeout_retry(_only_fail, 1, test=2)
        assert_equal(res, 5)
        assert_equal(delays, [0.05, 0.1, 0.2, 0.4, 0.8])

    @pytest.mark.parametrize('exc_factory', [
        lambda: __import__('requests').exceptions.ReadTimeout('read timed out'),
        lambda: __import__('requests').exceptions.ConnectionError('conn reset'),
        lambda: __import__('astroquery.exceptions').exceptions.TimeoutError('aq timeout'),
    ])
    def test_timeout_retry_transient_exceptions_and_exact_count(
        self, monkeypatch, exc_factory
    ):
        import time

        delays = []
        monkeypatch.setattr(time, 'sleep', delays.append)
        attempts = 0

        def flaky():
            nonlocal attempts
            attempts += 1
            if attempts <= 2:
                raise exc_factory()
            return 'ok'

        assert_equal(_timeout_retry(flaky, max_retries=2, backoff=0.1), 'ok')
        assert_equal(attempts, 3)
        assert_equal(delays, [0.1, 0.2])

        attempts = 0
        delays.clear()

        def always_fail():
            nonlocal attempts
            attempts += 1
            raise exc_factory()

        with pytest.raises(TimeoutError, match='TimeOut obtained in 2 retries'):
            _timeout_retry(always_fail, max_retries=2, backoff=0.1)
        assert_equal(attempts, 3)
        assert_equal(delays, [0.1, 0.2])

    def test_wrap_table(self):
        class StrObj__:
            def __init__(self, s):
                self._s = s

            def __str__(self):
                return str(self._s)

        tab = Table()
        tab['a'] = ['A3#Â'.encode('utf-8') for i in range(10)]
        tab['b'] = ['B3#Ê' for i in range(10)]
        tab['c'] = [StrObj__(i) for i in range(10)]
        tab['i8'] = np.arange(-5, 5, dtype=np.int8)
        tab['u8'] = np.arange(10, dtype=np.uint8)

        _fix_query_table(tab)

        assert_equal(len(tab), 10)
        assert_equal(tab['a'], ['A3#Â' for i in range(10)])
        assert_equal(tab['b'], ['B3#Ê' for i in range(10)])
        assert_equal(tab['c'], [f'{i}' for i in range(10)])
        assert_equal(tab['a'].dtype.char, 'U')
        assert_equal(tab['b'].dtype.char, 'U')
        assert_equal(tab['c'].dtype.char, 'U')
        assert_equal(tab['i8'].dtype, np.dtype(np.int8))
        assert_equal(tab['u8'].dtype, np.dtype(np.uint8))
        assert_equal(tab['i8'], np.arange(-5, 5, dtype=np.int8))
        assert_equal(tab['u8'], np.arange(10, dtype=np.uint8))

    def test_get_center_radius(self):
        ra = np.arange(11)
        dec = np.arange(11)
        c_ra, c_dec, rad = get_center_radius(ra, dec)
        assert_almost_equal(c_ra, 5.0, decimal=1)
        assert_almost_equal(c_dec, 5.0, decimal=1)
        center = SkyCoord(c_ra, c_dec, unit='deg')
        coords = SkyCoord(ra, dec, unit='deg')
        assert_almost_equal(rad, np.max(center.separation(coords).deg))
        assert_true(np.all(center.separation(coords).deg <= rad + 1e-12))

    def test_get_center_radius_wrap_and_edge_cases(self):
        c_ra, c_dec, rad = get_center_radius([359.0, 1.0], [0.0, 0.0])
        assert_almost_equal(c_ra, 0.0)
        assert_almost_equal(c_dec, 0.0)
        assert_almost_equal(rad, 1.0)

        c_ra, c_dec, rad = get_center_radius([0.0, 180.0], [89.0, 89.0])
        assert_almost_equal(c_dec, 90.0)
        assert_almost_equal(rad, 1.0)

        c_ra, c_dec, rad = get_center_radius([45.0], [-30.0])
        assert_almost_equal(c_ra, 45.0)
        assert_almost_equal(c_dec, -30.0)
        assert_almost_equal(rad, 0.0)

        c_ra, c_dec, rad = get_center_radius([0.0, 180.0], [0.0, 0.0])
        assert_almost_equal(c_ra, 0.0)
        assert_almost_equal(c_dec, 0.0)
        assert_almost_equal(rad, 180.0)

        with pytest.raises(ValueError, match='non-empty'):
            get_center_radius([], [])
        with pytest.raises(ValueError, match='equal size'):
            get_center_radius([1.0, 2.0], [1.0])

    @pytest.mark.parametrize('value', sirius_coords)
    def test_astroquery_skycoord_string_obj(self, value):
        skcord = astroquery_skycoord(value)
        assert_is_instance(skcord, SkyCoord)
        assert_almost_equal(skcord.ra.degree, 101.28715, decimal=3)
        assert_almost_equal(skcord.dec.degree, -16.7161158, decimal=3)

    def test_astroquery_skycoord_error(self):
        value = 'this should raise error'
        # The deliberately nonexistent name also produces a SIMBAD warning.
        with pytest.warns(NoResultsWarning, match='no data corresponding'):
            with pytest.raises(ValueError, match='could not be resolved'):
                astroquery_skycoord(value)

        with pytest.raises(ValueError, match='Center coordinates 1.0'):
            astroquery_skycoord(1.0)
        with pytest.raises(ValueError, match='not understood'):
            astroquery_skycoord([1.0, 2.0, 3.0])
        with pytest.raises(ValueError, match='not understood'):
            astroquery_skycoord(np.zeros((2, 2)))

    def test_astroquery_skycoord_bytes_and_retry(self, monkeypatch):
        import time

        monkeypatch.setattr(time, 'sleep', lambda _: None)
        sk_coord = astroquery_skycoord(b'06h45m09s -16d42m58s')
        assert_almost_equal(sk_coord.ra.degree, 101.2875, decimal=3)
        assert_almost_equal(sk_coord.dec.degree, -16.7161, decimal=3)

        attempts = 0

        class RetryingSimbad:
            def query_object(self, name):
                nonlocal attempts
                attempts += 1
                assert_equal(name, 'Sirius')
                if attempts == 1:
                    raise TimeoutError('temporary')
                return Table({'ra': [101.25], 'dec': [-16.5]})

        resolved = astroquery_skycoord(b'Sirius', simbad=RetryingSimbad())
        assert_equal(attempts, 2)
        assert_almost_equal(resolved.ra.degree, 101.25)
        assert_almost_equal(resolved.dec.degree, -16.5)

    def test_sesame_resolver_and_skycoord_fallback(self, monkeypatch, caplog):
        import time
        from types import SimpleNamespace
        import requests
        from pyvo.dal.exceptions import DALServiceError
        from astropop.catalogs.sesame import SesameNameResolver

        monkeypatch.setattr(time, 'sleep', lambda _: None)

        with pytest.raises(ValueError, match='At least one Sesame mirror'):
            SesameNameResolver(mirrors=[])
        with pytest.raises(ValueError, match='databases must be a non-empty'):
            SesameNameResolver(databases=' ')
        with pytest.raises(ValueError, match='timeout must be a positive'):
            SesameNameResolver(timeout=0)

        custom = SesameNameResolver(
            mirrors=['https://m1.example/sesame/', 'https://m2.example/sesame'],
            databases='SN',
            timeout=5,
        )
        assert_equal(
            custom.mirrors,
            ('https://m1.example/sesame', 'https://m2.example/sesame'),
        )
        assert_equal(custom.databases, 'SN')
        assert_equal(custom.timeout, 5.0)
        for bad_name in ('', '   ', 123):
            with pytest.raises(ValueError, match='Object name must be a non-empty'):
                custom.resolve(bad_name)

        class BrokenSimbad:
            def query_object(self, name):
                raise DALServiceError('404 Not Found')

        sesame_ok = (
            b'<?xml version="1.0"?>'
            b'<Sesame><Target><Resolver>'
            b'<jradeg>132.8458</jradeg><jdedeg>11.8139</jdedeg>'
            b'</Resolver></Target></Sesame>'
        )
        sesame_empty = b'<?xml version="1.0"?><Sesame><Target/></Sesame>'

        responses = [
            SimpleNamespace(content=sesame_ok, raise_for_status=lambda: None),
            requests.exceptions.ReadTimeout('mirror 1 slow'),
            SimpleNamespace(content=sesame_ok, raise_for_status=lambda: None),
            SimpleNamespace(content=sesame_empty, raise_for_status=lambda: None),
            requests.exceptions.ConnectionError('m1 down'),
            requests.exceptions.ConnectionError('m2 down'),
            requests.exceptions.ConnectionError('m3 down'),
            requests.exceptions.ConnectionError('m4 down'),
        ]

        def fake_get(url, timeout=10):
            item = responses.pop(0)
            if isinstance(item, Exception):
                raise item
            return item

        monkeypatch.setattr(requests, 'get', fake_get)

        sk_direct = custom(b'M67')
        assert_almost_equal(sk_direct.ra.degree, 132.8458, decimal=4)
        assert_almost_equal(sk_direct.dec.degree, 11.8139, decimal=4)

        with caplog.at_level('WARNING', logger='astropop'):
            sk = astroquery_skycoord('M67', simbad=BrokenSimbad())
        assert_in('falling back to Sesame', caplog.text)
        assert_almost_equal(sk.ra.degree, 132.8458, decimal=4)
        assert_almost_equal(sk.dec.degree, 11.8139, decimal=4)

        with pytest.raises(ValueError, match='could not be resolved'):
            astroquery_skycoord('NoSuchObject', simbad=BrokenSimbad())

        with pytest.raises(DALServiceError, match='404 Not Found'):
            astroquery_skycoord('M67', simbad=BrokenSimbad())

    def test_astroquery_radius(self):
        ang = Angle(1.0, unit='degree')
        stra = '1d'
        strb = '3600 arcsec'
        inta = 1

        assert_equal(astroquery_radius(ang), Angle("1.0d"))
        assert_equal(astroquery_radius(stra), Angle("1.0d"))
        assert_equal(astroquery_radius(strb), Angle("1.0d"))
        assert_equal(astroquery_radius(inta), Angle("1.0d"))
        assert_equal(astroquery_radius(b'1d'), Angle("1.0d"))
        assert_equal(astroquery_radius(np.int64(1)), Angle("1.0d"))
        assert_equal(astroquery_radius(np.float32(1.5)), Angle("1.5d"))

    def test_astroquery_radius_error(self):
        not_angle = '10 not angle'
        with pytest.raises(ValueError, match='Invalid character at col'):
            astroquery_radius(not_angle)
        for bad in (True, False, np.bool_(True), 1 + 2j, np.complex128(1 + 0j)):
            with pytest.raises(ValueError, match='not supported for radius'):
                astroquery_radius(bad)
        with pytest.raises(TypeError, match='not supported.'):
            astroquery_radius([])

    def test_astroquery_query_error(self):
        def return_none(a, b=1):
            return None
        with pytest.raises(RuntimeError, match='No online catalog result'):
            astroquery_query(return_none, 1, b=1)

    def test_patch_safe_remove_cache_file(self):
        from astropop.catalogs._online_tools import _patch_safe_remove_cache_file

        class Client:
            def remove_cache_file(self, path):
                if path == 'missing':
                    raise FileNotFoundError(path)
                raise PermissionError(path)

        client = _patch_safe_remove_cache_file(Client())
        # Idempotent wrapping.
        _patch_safe_remove_cache_file(client)
        assert_is_none(client.remove_cache_file('missing'))
        with pytest.raises(PermissionError, match='blocked'):
            client.remove_cache_file('blocked')

    @pytest.mark.parametrize('failure_mode, start_server, end_server', [
        ('timeout', 'vizier.cfa.harvard.edu', 'vizier.cds.unistra.fr'),
        ('parse_error', 'vizier.cfa.harvard.edu', 'vizier.cds.unistra.fr'),
        ('none', 'vizier.cfa.harvard.edu', 'vizier.cds.unistra.fr'),
        ('http_404', 'vizier.cds.unistra.fr', 'vizier.cfa.harvard.edu'),
    ])
    def test_vizier_query_region_mirror_fallback(
        self, monkeypatch, caplog, failure_mode, start_server, end_server
    ):
        import time
        import requests
        from astroquery.exceptions import TableParseError
        from astropop.catalogs._online_tools import _vizier_query_region

        monkeypatch.setattr(time, 'sleep', lambda _: None)
        expected = TableList([('example', Table({'x': [1]}))])
        tried_servers = []

        class FlakyVizier:
            VIZIER_SERVER = start_server

            def query_region(self, center, radius):
                tried_servers.append(self.VIZIER_SERVER)
                if self.VIZIER_SERVER == start_server:
                    if failure_mode == 'timeout':
                        raise requests.exceptions.ReadTimeout('mirror slow')
                    if failure_mode == 'parse_error':
                        raise TableParseError('invalid HTML')
                    if failure_mode == 'http_404':
                        raise requests.exceptions.HTTPError('404 Not Found')
                    return None
                return expected

        caplog.set_level('WARNING', logger='astropop')
        result = _vizier_query_region(
            FlakyVizier(), SkyCoord(10.0, -20.0, unit='deg'), Angle('0.1 deg')
        )
        assert_true(result is expected)
        assert_equal(tried_servers[0], start_server)
        assert_equal(tried_servers[-1], end_server)
        assert_in('temporarily falling back', caplog.text)

    def test_vizier_query_region_empty_and_exhausted(self, monkeypatch):
        import time
        from astroquery.exceptions import TableParseError
        from astropop.catalogs._online_tools import _vizier_query_region

        monkeypatch.setattr(time, 'sleep', lambda _: None)
        center = SkyCoord(10.0, -20.0, unit='deg')
        radius = Angle('0.1 deg')

        class EmptyVizier:
            VIZIER_SERVER = 'vizier.cfa.harvard.edu'
            calls = []

            def query_region(self, c, radius):
                self.calls.append(self.VIZIER_SERVER)
                return TableList([])

        empty_client = EmptyVizier()
        res = _vizier_query_region(empty_client, center, radius)
        assert_equal(len(res), 0)
        assert_equal(empty_client.calls, ['vizier.cfa.harvard.edu'])

        class AllFailVizier:
            VIZIER_SERVER = 'vizier.cfa.harvard.edu'

            def query_region(self, c, radius):
                raise TableParseError('html error')

        with pytest.raises(TableParseError, match='html error'):
            _vizier_query_region(AllFailVizier(), center, radius)

        class AllNoneVizier:
            VIZIER_SERVER = 'vizier.cfa.harvard.edu'

            def query_region(self, c, radius):
                return None

        assert_is_none(_vizier_query_region(AllNoneVizier(), center, radius))

        class NoServerAttrError:
            def query_region(self, c, radius):
                raise TableParseError('no attr')

        with pytest.raises(TableParseError, match='no attr'):
            _vizier_query_region(NoServerAttrError(), center, radius)

        class NoServerAttrNone:
            def query_region(self, c, radius):
                return None

        assert_is_none(_vizier_query_region(NoServerAttrNone(), center, radius))

    def test_votable_error_message_and_async_failover(self, monkeypatch, caplog):
        import time
        import requests
        from types import SimpleNamespace
        from astropop.catalogs._online_tools import (
            _vizier_query_region,
            _votable_error_message,
        )

        monkeypatch.setattr(time, 'sleep', lambda _: None)
        center = SkyCoord(10.0, -20.0, unit='deg')
        radius = Angle('0.1 deg')

        assert_equal(_votable_error_message(SimpleNamespace(content=None)), '')
        assert_equal(_votable_error_message(SimpleNamespace(content=b'not xml')), '')
        assert_equal(_votable_error_message(SimpleNamespace(content=b'<broken')), '')

        ok_xml = (
            b'<?xml version="1.0"?>'
            b'<VOTABLE version="1.3" xmlns="http://www.ivoa.net/xml/VOTable/v1.3">'
            b'<RESOURCE><INFO name="QUERY_STATUS" value="OK"/></RESOURCE>'
            b'</VOTABLE>'
        )
        assert_equal(_votable_error_message(SimpleNamespace(content=ok_xml)), '')

        err_xml = (
            b'<?xml version="1.0"?>'
            b'<VOTABLE version="1.3" xmlns="http://www.ivoa.net/xml/VOTable/v1.3">'
            b'<INFO name="Error" value="The database is not currently reachable."/>'
            b'<RESOURCE/>'
            b'</VOTABLE>'
        )
        assert_in('not currently reachable',
                  _votable_error_message(SimpleNamespace(content=err_xml)))

        resource_err_xml = (
            b'<?xml version="1.0"?>'
            b'<VOTABLE version="1.3" xmlns="http://www.ivoa.net/xml/VOTable/v1.3">'
            b'<RESOURCE>'
            b'<INFO name="QUERY_STATUS" value="ERROR">(pipe) interrupted</INFO>'
            b'</RESOURCE>'
            b'</VOTABLE>'
        )
        assert_equal(
            _votable_error_message(SimpleNamespace(content=resource_err_xml)),
            'ERROR (pipe) interrupted',
        )

        blank_err_xml = (
            b'<?xml version="1.0"?>'
            b'<VOTABLE version="1.3" xmlns="http://www.ivoa.net/xml/VOTable/v1.3">'
            b'<INFO name="Error" value=""/>'
            b'</VOTABLE>'
        )
        assert_equal(
            _votable_error_message(SimpleNamespace(content=blank_err_xml)),
            'VizieR reported an error in VOTable response.',
        )

        expected = TableList([('ok', Table({'x': [1]}))])
        tried = []

        class AsyncMirrorClient:
            VIZIER_SERVER = 'vizier.cds.unistra.fr'

            def query_region_async(self, c, radius):
                tried.append(self.VIZIER_SERVER)
                if self.VIZIER_SERVER == 'vizier.cds.unistra.fr':
                    def _fail():
                        raise requests.exceptions.HTTPError('404 Not Found')

                    return SimpleNamespace(content=b'', raise_for_status=_fail)
                if self.VIZIER_SERVER == 'vizier.cfa.harvard.edu':
                    return SimpleNamespace(content=err_xml, raise_for_status=lambda: None)
                return SimpleNamespace(content=ok_xml, raise_for_status=lambda: None)

            def _parse_result(self, response):
                if response.content == ok_xml:
                    return expected
                return TableList([])

        caplog.set_level('WARNING', logger='astropop')
        res = _vizier_query_region(AsyncMirrorClient(), center, radius)
        assert_true(res is expected)
        assert_equal(
            tried,
            ['vizier.cds.unistra.fr', 'vizier.cfa.harvard.edu', 'vizier.idia.ac.za'],
        )
        assert_in('temporarily falling back', caplog.text)

        valid_empty_tried = []

        class ValidEmptyAsyncClient:
            VIZIER_SERVER = 'vizier.cds.unistra.fr'

            def query_region_async(self, c, radius):
                valid_empty_tried.append(self.VIZIER_SERVER)
                return SimpleNamespace(content=ok_xml, raise_for_status=lambda: None)

            def _parse_result(self, response):
                return TableList([])

        empty_res = _vizier_query_region(ValidEmptyAsyncClient(), center, radius)
        assert_equal(len(empty_res), 0)
        assert_equal(valid_empty_tried, ['vizier.cds.unistra.fr'])


class Test_DummySourcesCatalog:
    # Test things handled by the base catalog
    def test_catalog_creation(self):
        c = DummySourcesCatalog(sirius_coords[-1], search_radius[0])
        assert_is_instance(c, SourcesCatalog)
        c = DummySourcesCatalog(sirius_coords[-1], search_radius[0],
                                band='A')
        assert_is_instance(c, SourcesCatalog)
        c_arr = DummySourcesCatalog(sirius_coords[-1], search_radius[0],
                                    band=np.array(['A']))
        assert_equal(c_arr.filters, ['A'])

        with pytest.raises(TypeError):
            DummySourcesCatalog()

    @pytest.mark.parametrize('radius', search_radius)
    @pytest.mark.parametrize('center', [
        sirius_coords[0],
        *sirius_coords[1:],
    ])
    def test_catalog_center_radius(self, center, radius):
        c = DummySourcesCatalog(center, radius)

        assert_is_instance(c.center, SkyCoord)
        assert_almost_equal(c.center.ra.degree, 101.287155, decimal=3)
        assert_almost_equal(c.center.dec.degree, -16.7161158, decimal=3)

        assert_is_instance(c.radius, Angle)
        assert_almost_equal(c.radius.degree, 0.1)

    def test_catalog_properties(self):
        c = DummySourcesCatalog(sirius_coords[-1], search_radius[0])
        assert_is_instance(c.sources_id(), np.ndarray)
        assert_equal(c.sources_id().shape, (4))
        assert_is_instance(c.skycoord(), SkyCoord)
        assert_is_instance(c.ra_dec_list(), np.ndarray)
        assert_equal(c.ra_dec_list().shape, (4, 2))
        assert_is_instance(c.mag_list('A'), np.ndarray)
        assert_equal(c.mag_list('A').shape, (4, 2))

        assert_equal(c.sources_id(), sources['id'])
        assert_almost_equal(c.ra_dec_list()[:, 0], sources['ra'])
        assert_almost_equal(c.ra_dec_list()[:, 1], sources['dec'])
        assert_almost_equal(c.mag_list('A')[:, 0], sources['mag'])
        assert_almost_equal(c.mag_list('A')[:, 1], sources['mag_error'])

    def test_catalog_table(self):
        c = DummySourcesCatalog(sirius_coords[-1], search_radius[0])
        t = c.table()
        assert_is_instance(t, Table)
        assert_equal(t.colnames, ['id', 'ra', 'dec', 'pm_ra_cosdec',
                                  'pm_dec', 'A', 'A_error',
                                  'B', 'B_error'])
        assert_equal(t['id'], sources['id'])
        assert_almost_equal(t['ra'], sources['ra'])
        assert_almost_equal(t['dec'], sources['dec'])
        assert_almost_equal(t['pm_ra_cosdec'], sources['pm_ra'])
        assert_almost_equal(t['pm_dec'], sources['pm_dec'])
        assert_almost_equal(t['A'], sources['mag'])
        assert_almost_equal(t['B_error'], sources['mag_error'])

    def test_catalog_getitem_number(self):
        c = DummySourcesCatalog(sirius_coords[-1], search_radius[0])
        nc = c[0]
        assert_equal(nc.sources_id(), sources['id'][0])
        assert_almost_equal(nc.ra_dec_list(),
                            [[sources['ra'][0], sources['dec'][0]]])
        assert_almost_equal(nc.mag_list('A'),
                            [[sources['mag'][0], sources['mag_error'][0]]])

    def test_catalog_getitem_array(self):
        c = DummySourcesCatalog(sirius_coords[-1], search_radius[0])
        for items in [[2, 3], slice(2, None), np.array([2, 3])]:
            nc = c[items]
            assert_equal(len(nc), 2)
            assert_equal(nc.sources_id(), sources['id'][2:])
            assert_almost_equal(nc.ra_dec_list()[:, 0], sources['ra'][2:])
            assert_almost_equal(nc.ra_dec_list()[:, 1], sources['dec'][2:])
            assert_almost_equal(nc.table()['pm_ra_cosdec'], sources['pm_ra'][2:])
            assert_almost_equal(nc.table()['pm_dec'], sources['pm_dec'][2:])
            assert_almost_equal(nc.mag_list('A')[:, 0], sources['mag'][2:])
            assert_almost_equal(nc.mag_list('A')[:, 1], sources['mag_error'][2:])

        # Ensure error is raised when a list of strings
        with pytest.raises(KeyError):
            c['id', 'ra']

        with pytest.raises(KeyError):
            c[(2, 3)]

    def test_catalog_getitem_columns(self):
        c = DummySourcesCatalog(sirius_coords[-1], search_radius[0])
        for i in sources.colnames:
            assert_equal(c[i], sources[i])

        with pytest.raises(KeyError):
            c['no column']

    def test_catalog_len(self):
        c = DummySourcesCatalog(sirius_coords[-1], search_radius[0])
        assert_equal(len(c), 4)
        assert_equal(len(c[0]), 1)

    def test_catalog_match_objects(self):
        c = DummySourcesCatalog(sirius_coords[-1], search_radius[0])
        m = c.match_objects([0.52525258, 0.87265989, 4.16526547],
                            [3.65404807, 5.50588171, 3.80703142],
                            limit_angle='1 arcsec')
        assert_is_instance(m, SourcesCatalog)
        assert_equal(m.sources_id(), ['id2', '', 'id4'])
        assert_almost_equal(m.ra_dec_list()[:, 0], [0.52522258, np.nan, 4.16520547])
        assert_almost_equal(m.ra_dec_list()[:, 1], [3.65404807, np.nan, 3.80703142])
        assert_almost_equal(m.mag_list('A')[:, 0], [3.00, np.nan, 4.81], decimal=2)
        assert_almost_equal(m.mag_list('A')[:, 1], [0.02, np.nan, 0.03], decimal=2)
        assert_almost_equal(m.mag_list('B')[:, 0], [3.00, np.nan, 4.81], decimal=2)
        assert_almost_equal(m.mag_list('B')[:, 1], [0.02, np.nan, 0.03], decimal=2)

    def test_catalog_band(self):
        c = DummySourcesCatalog(sirius_coords[-1], search_radius[0],
                                band='A')
        assert_equal(c.filters, ['A'])

        # default behavior is all
        c = DummySourcesCatalog(sirius_coords[-1], search_radius[0])
        assert_equal(c.filters, ['A', 'B'])
        c = DummySourcesCatalog(sirius_coords[-1], search_radius[0],
                                band='all')
        assert_equal(c.filters, ['A', 'B'])

        # None should have no filters
        c = DummySourcesCatalog(sirius_coords[-1], search_radius[0],
                                band=None)
        assert_equal(c.filters, [])

    def test_catalog_invalid_band(self):
        for i in ['C', ('A', 'C'), ['A', 'C']]:
            with pytest.raises(ValueError,
                               match='not available for this catalog'):
                c = DummySourcesCatalog(sirius_coords[-1], search_radius[0],
                                        band=i)
        c = DummySourcesCatalog(sirius_coords[-1], search_radius[0])
        with pytest.raises(ValueError, match='not available'):
            c.mag_list('C')

        D = DummySourcesCatalog
        D._available_filters = None
        with pytest.raises(ValueError, match='No filters'):
            c = D(sirius_coords[-1], search_radius[0], band='A')


class Test_SimbadTAP:
    def test_tap_flux_rows_preserve_source_order_filters_and_missing_values(self):
        query = Table({'main_id': ['z', 'z', 'a'],
                       'ra': [20., 20., 10.], 'dec': [-2., -2., -1.],
                       'pmra': [1., 1., 2.], 'pmdec': [3., 3., 4.],
                       'coo_bibcode': ['coords-z', 'coords-z', 'coords-a'],
                       'flux.filter': ['R', 'r', 'R'],
                       'flux': [4., 5., 6.],
                       'flux.bibcode': ['upper', 'lower', 'other']})
        query['flux_err'] = MaskedColumn([0.1, 0.2, 999.], mask=[False, False, True])
        original = query.copy()
        result = _normalize_tap_result(query, ['R', 'r', 'V'])
        assert list(result['MAIN_ID']) == ['z', 'a']
        np.testing.assert_allclose(result['RA'], [20., 10.])
        np.testing.assert_allclose(result['FLUX_R'], [4., 6.])
        np.testing.assert_allclose(result['FLUX_r'], [5., np.nan])
        np.testing.assert_allclose(result['FLUX_ERROR_R'], [0.1, np.nan])
        assert list(result['FLUX_BIBCODE_R']) == ['upper', 'other']
        assert list(result['FLUX_BIBCODE_r']) == ['lower', '']
        assert np.all(np.isnan(result['FLUX_V']))
        assert query.colnames == original.colnames
        assert len(query) == 3

    def test_tap_without_photometry(self):
        query = Table({'main_id': ['star'], 'ra': [20.], 'dec': [-2.],
                       'pmra': [1.], 'pmdec': [3.], 'coo_bibcode': ['reference']})
        result = _normalize_tap_result(query, [])
        assert list(result['MAIN_ID']) == ['star']
        assert 'FLUX_V' not in result.colnames

    def test_tap_duplicate_band_keeps_first_row_and_skips_unrequested(self):
        query = Table({
            'main_id': ['b', 'b', 'b', 'a'],
            'ra': [10., 10., 10., 20.],
            'dec': [-1., -1., -1., -2.],
            'pmra': [1., 1., 1., 2.],
            'pmdec': [3., 3., 3., 4.],
            'coo_bibcode': ['cb', 'cb', 'cb', 'ca'],
            'flux.filter': ['V', 'V', 'I', 'V'],
            'flux': [11.0, 99.0, 10.5, 12.0],
            'flux_err': [0.05, 0.5, 0.04, 0.06],
            'flux.bibcode': ['first', 'second', 'iband', 'abib'],
        })
        result = _normalize_tap_result(query, ['V'])
        assert list(result['MAIN_ID']) == ['b', 'a']
        np.testing.assert_allclose(result['FLUX_V'], [11.0, 12.0])
        assert list(result['FLUX_BIBCODE_V']) == ['first', 'abib']
        assert 'FLUX_I' not in result.colnames

    def test_tap_catalog_sorts_sources_and_preserves_photometry(self, monkeypatch):
        import importlib
        from astropy import units as u
        module = importlib.import_module('astropop.catalogs.simbad')

        class Simbad:
            tap = None

            def add_votable_fields(self, *fields):
                assert 'pm' not in fields

            def query_region(self, center, radius):
                assert self.ROW_LIMIT == -1
                table = Table({'main_id': ['far', 'near'],
                               'ra': [21., 20.], 'dec': [-2., -2.],
                               'coo_bibcode': ['far-coords', 'near-coords'],
                               'flux.filter': ['V', 'V'], 'flux': [8., 4.],
                               'flux_err': [0.2, 0.1],
                               'flux.bibcode': ['far-flux', 'near-flux']})
                table['pmra'] = [1., 2.] * u.mas / u.yr
                table['pmdec'] = [3., 4.] * u.mas / u.yr
                return table

        monkeypatch.setattr(module, 'Simbad', Simbad)
        catalog = module.SimbadCatalog((20., -2.), '2 deg', band='V')
        assert list(catalog.sources_id()) == ['near', 'far']
        np.testing.assert_allclose(catalog.mag_list('V'), [[4., 0.1], [8., 0.2]])
        assert list(catalog.magnitudes_bibcode('V')) == ['near-flux', 'far-flux']
        assert list(catalog.coordinates_bibcode()) == ['near-coords', 'far-coords']

    def test_identifier_prefix_does_not_match_double_star(self, monkeypatch):
        import importlib
        module = importlib.import_module('astropop.catalogs.simbad')

        class Simbad:
            def query_region(self, center, radius):
                return Table({'main_id': ['* target'], 'ra': [20.], 'dec': [-2.]})

            def query_objectids(self, name):
                return Table({'id': ['** unrelated', '* target', 'NAME Target']})

        monkeypatch.setattr(module, 'Simbad', Simbad)
        assert module.simbad_query_id(20., -2., '1s', name_order=['*']) == 'target'
        assert module.simbad_query_id(20., -2., '1s', name_order=['NAME']) == 'Target'

    def test_tap_masked_pm_and_empty_table(self, monkeypatch):
        from astropy import units as u
        from astropop.catalogs import simbad as module

        class EmptySimbad:
            tap = None

            def add_votable_fields(self, *fields):
                return

            def query_region(self, center, radius):
                return Table({'main_id': [], 'ra': [], 'dec': [],
                              'pmra': [], 'pmdec': [], 'coo_bibcode': []})

        monkeypatch.setattr(module, 'Simbad', EmptySimbad)
        with pytest.raises(EmptyCatalogError, match='No sources found in'):
            module.SimbadCatalog((20., -2.), '1 arcmin')

        class MaskedPMSimbad(EmptySimbad):
            def query_region(self, center, radius):
                table = Table({'main_id': ['* star1', '* star2'],
                               'ra': [20., 20.01], 'dec': [-2., -2.],
                               'coo_bibcode': ['bib1', 'bib2']})
                table['pmra'] = MaskedColumn([1e20, 3.0], mask=[True, False],
                                             fill_value=1e20, unit=u.mas / u.yr)
                table['pmdec'] = MaskedColumn([1e20, 5.0], mask=[True, False],
                                              fill_value=1e20, unit=u.mas / u.yr)
                return table

        monkeypatch.setattr(module, 'Simbad', MaskedPMSimbad)
        cat = module.SimbadCatalog((20., -2.), '1 arcmin')
        sk = cat.skycoord()
        assert_true(np.isnan(sk.pm_ra_cosdec.value[0]))
        assert_true(np.isnan(sk.pm_dec.value[0]))
        assert_almost_equal(sk.pm_ra_cosdec.value[1], 3.0)
        assert_almost_equal(sk.pm_dec.value[1], 5.0)


class Test_Simbad():
    def test_simbad_creation_errors(self):
        # Need arguments
        with pytest.raises(TypeError):
            SimbadCatalog()
        with pytest.raises(TypeError):
            SimbadCatalog('test')

        # generic search ok
        SimbadCatalog('Sirius', '0.05d')

    @pytest.mark.parametrize('radius', search_radius)
    @pytest.mark.parametrize('center', sirius_coords)
    def test_csimbad_creation_params(self, center, radius):
        s = SimbadCatalog(center, radius, band='V')
        assert_equal(s.sources_id()[0], '* alf CMa')
        assert_almost_equal(s.ra_dec_list()[0], [101.287155, -16.7161158],
                            decimal=5)
        assert_almost_equal(s.magnitude('V')[0].nominal, -1.46)

        assert_is_instance(s.center, SkyCoord)
        assert_almost_equal(s.center.ra.degree, 101.287155, decimal=3)
        assert_almost_equal(s.center.dec.degree, -16.7161158, decimal=3)

        assert_is_instance(s.radius, Angle)
        assert_almost_equal(s.radius.degree, 0.1)

    def test_simbad_properties_types(self):
        s = SimbadCatalog(sirius_coords[0], search_radius[0], band='V')

        assert_is_instance(s.sources_id(), np.ndarray)
        assert_equal(s.sources_id().shape, (len(s)))
        assert_is_instance(s.skycoord(), SkyCoord)
        assert_is_instance(s.magnitude('V'), QFloat)
        assert_is_instance(s.ra_dec_list(), np.ndarray)
        assert_equal(s.ra_dec_list().shape, (len(s), 2))
        assert_is_instance(s.mag_list('V'), np.ndarray)
        assert_equal(s.mag_list('V').shape, (len(s), 2))
        assert_is_instance(s.coordinates_bibcode(), np.ndarray)
        assert_equal(s.coordinates_bibcode().shape, (len(s),))
        assert_is_instance(s.magnitudes_bibcode('V'), np.ndarray)
        assert_equal(s.magnitudes_bibcode('V').shape, (len(s),))

    def test_simbad_properties_table(self):
        s = SimbadCatalog(sirius_coords[0], search_radius[0], band='V')
        t = s.table()
        assert_is_instance(t, Table)
        assert_equal(len(t), len(s))
        colnames = ['id', 'ra', 'dec', 'pm_ra_cosdec', 'pm_dec',
                    'V', 'V_error']
        assert_equal(t.colnames, colnames)
        assert_equal(t['id'][0], '* alf CMa')
        assert_almost_equal(t['ra'][0], 101.287155)
        assert_almost_equal(t['dec'][0], -16.7161158)
        assert_almost_equal(t['V'][0], -1.46, decimal=2)
        assert_true(np.isnan(t['V_error'][0]))

    def test_simbad_default_band(self):
        s = SimbadCatalog(sirius_coords[0], search_radius[0])
        assert_equal(s.filters, [])
        assert_is_none(s._mags_table)
        with pytest.raises(ValueError, match='This SourcesCatalog has no'):
            s.mag_list('V')

    def test_simbad_bands_all(self):
        s = SimbadCatalog(sirius_coords[0], search_radius[0],
                                 band='all')
        assert_equal(s.filters, s._available_filters)

    def test_simbad_coords_bibcode(self):
        s = SimbadCatalog(sirius_coords[0], '10 arcsec')
        assert_is_instance(s.coordinates_bibcode(), np.ndarray)
        assert_equal(s.coordinates_bibcode()[0], '2007A&A...474..653V')

    def test_simbad_mags_bibcode(self):
        s = SimbadCatalog(sirius_coords[0], '10 arcsec',
                                 band=['V', 'B', 'R'])
        assert_equal(s.magnitudes_bibcode('V')[0], '2002yCat.2237....0D')
        assert_equal(s.magnitudes_bibcode('B')[0], '2002yCat.2237....0D')
        assert_equal(s.magnitudes_bibcode('R')[0], '2002yCat.2237....0D')

    def test_simbad_available_filters(self):
        s = SimbadCatalog(sirius_coords[0], '10 arcsec',
                                 band=['V', 'B', 'R'])
        assert_equal(s.available_filters,
                     ['B', 'V', 'R', 'I', 'J', 'H', 'K',
                      'u', 'g', 'r', 'i', 'z'])


class Test_SimbadQueryID:
    @pytest.mark.parametrize('order, expect', [(None, 'alf CMa'),
                                               (['NAME'], 'Sirius A'),
                                               (['*'], 'alf CMa'),
                                               (['HIP'], 'HIP 32349'),
                                               (['HIC', 'HD'], 'HIC 32349'),
                                               (['NONE', 'HD'], 'HD 48915A'),
                                               (['UBV M', 'HD'],
                                                'UBV M 12413')])
    def test_simbad_query_id(self, order, expect):
        idn = simbad_query_id(101.28715, -16.7161158, '5s', name_order=order)
        assert_equal(idn, expect)

    @pytest.mark.parametrize('coords,name', [((16.82590917, -72.4676825),
                                              'HD 6884'),
                                             ((86.46641167, -67.24053806),
                                              'LHA 120-S 61')])
    def test_simbad_query_id_non_default(self, coords, name):
        order = ['NAME', 'HD', 'HR', 'HYP', 'AAVSO', 'LHA']
        idn = simbad_query_id(*coords, '5s', name_order=order)
        assert_equal(idn, name)

    def test_simbad_query_id_multiple(self):
        ra = [101.28715, 88.79293875, 191.93028625]
        dec = [-16.7161158, 7.40706389, -59.68877194]
        name = ['alf CMa', 'alf Ori', 'bet Cru']
        res = simbad_query_id(ra, dec, '2s')
        assert_equal(res, name)

    @pytest.mark.parametrize('raw, expected', [
        ('NGC 224', 'NGC 224'),
        ('M 31', 'M 31'),
        ('AAVSO 000-BBB-123', 'AAVSO 000-BBB-123'),
        ('NAME Vega', 'Vega'),
        ('NAME   Sirius  ', 'Sirius'),
        ('* alf CMa', 'alf CMa'),
        ('**  alf   CMa', 'alf CMa'),
        ('V* R Leo', 'V* R Leo'),
        (b'NGC   224', 'NGC 224'),
    ])
    def test_strip_spaces_preserves_catalog_prefixes(self, raw, expected):
        from astropop.catalogs.simbad import _strip_spaces

        assert_equal(_strip_spaces(raw), expected)

    def test_simbad_query_id_lazy_objectids_and_hip(self, monkeypatch):
        from astropop.catalogs import simbad as simbad_mod

        objectids_calls = []

        class MockSimbad:
            def query_region(self, center, radius):
                return Table({'main_id': ['HD 1234'], 'ra': [10.0], 'dec': [20.0]})

            def query_objectids(self, name):
                objectids_calls.append(name)
                return Table({'id': [b'HD 1234', b'HIP 9999']})

        assert_equal(_DEFAULT_NAME_ORDER := simbad_mod._DEFAULT_NAME_ORDER,
                     ('MAIN_ID', 'NAME', 'HD', 'HR', 'HIP', 'TYC', 'AAVSO'))
        assert_not_in('HYP', _DEFAULT_NAME_ORDER)

        monkeypatch.setattr(simbad_mod, 'Simbad', MockSimbad)

        # Default name_order returns MAIN_ID without calling query_objectids.
        assert_equal(simbad_mod.simbad_query_id(10.0, 20.0, '5s'), 'HD 1234')
        assert_equal(objectids_calls, [])

        # Matching main_id prefix directly avoids query_objectids too.
        assert_equal(
            simbad_mod.simbad_query_id(10.0, 20.0, '5s', name_order=['HD', 'HIP']),
            'HD 1234',
        )
        assert_equal(objectids_calls, [])

        # Bytes identifiers and HIP prefix work when query_objectids is needed.
        assert_equal(
            simbad_mod._simbad_query_id(10.0, 20.0, '5s', name_order=['HIP']),
            'HIP 9999',
        )
        assert_equal(objectids_calls, ['HD 1234'])

        # Missing or None query_objectids response returns empty string cleanly.
        class EmptyObjectIds(MockSimbad):
            def query_objectids(self, name):
                return None

        monkeypatch.setattr(simbad_mod, 'Simbad', EmptyObjectIds)
        assert_equal(
            simbad_mod._simbad_query_id(10.0, 20.0, '5s', name_order=['HIP']),
            '',
        )

    def test_simbad_query_id_sequences_and_errors(self, monkeypatch):
        from astropop.catalogs import simbad as simbad_mod

        region_calls = []

        class CountingSimbad:
            def query_region(self, center, radius):
                region_calls.append(center.ra.deg)
                return Table({
                    'main_id': [f'OBJ {len(region_calls)}'],
                    'ra': [center.ra.deg],
                    'dec': [center.dec.deg],
                })

        monkeypatch.setattr(simbad_mod, 'Simbad', CountingSimbad)

        assert_equal(simbad_mod.simbad_query_id([], [], '2s'), [])
        assert_equal(region_calls, [])

        single_list = simbad_mod.simbad_query_id([10.0], [-5.0], '2s')
        assert_is_instance(single_list, list)
        assert_equal(single_list, ['OBJ 1'])
        assert_equal(len(region_calls), 1)

        region_calls.clear()
        many = simbad_mod.simbad_query_id([10.0, 20.0, 30.0], [-5.0, 0.0, 5.0], '2s')
        assert_equal(many, ['OBJ 1', 'OBJ 2', 'OBJ 3'])
        assert_equal(len(region_calls), 3)

        with pytest.raises(ValueError, match='equal length'):
            simbad_mod.simbad_query_id([10.0, 20.0], [-5.0], '2s')
        with pytest.raises(ValueError, match='equal length'):
            simbad_mod.simbad_query_id(np.zeros((2, 2)), np.zeros((2, 2)), '2s')


class Test_VizierAliases:
    @pytest.mark.parametrize('legacy_names', [False, True])
    def test_column_aliases_preserve_filter_api(
            self, monkeypatch, legacy_names):
        from astropop.catalogs.backends import VizierBackend, vizier as vizier_backend

        class ExampleAliasedCatalog(SurveyCatalog):
            name = 'example_alias'
            description = 'Aliased example catalog'
            available_filters_doc = {'g_': 'Sloan g'}
            backends = (VizierBackend('example'),)
            vizier_columns = ('+_r', '**')
            column_aliases = {"g'mag": 'g_mag', "e_g'mag": 'e_g_mag',
                              '2MASS': '_2MASS'}
            ra_column = 'RAJ2000'
            dec_column = 'DEJ2000'
            id_columns = ('_2MASS',)

        class FakeVizier:
            def __init__(self, catalog, columns, column_filters=None):
                assert "g'mag" in columns
                assert 'g_mag' not in columns

            def query_region(self, center, radius):
                table = Table({'2MASS': ['source']})
                table['RAJ2000'] = [20.] * u.deg
                table['DEJ2000'] = [-2.] * u.deg
                table["g'mag"] = [12.] * u.mag
                table["e_g'mag"] = [0.1] * u.mag
                if legacy_names:
                    for raw, alias in ExampleAliasedCatalog.column_aliases.items():
                        table.rename_column(raw, alias)
                return [table]

        monkeypatch.setattr(vizier_backend, 'Vizier', FakeVizier)
        result = ExampleAliasedCatalog((20., -2.), '1s')
        assert result.filters == ['g_']
        assert list(result.sources_id()) == ['source']
        np.testing.assert_allclose(result.mag_list('g_'), [[12., 0.1]])


class Test_VizierGeneral:
    def test_print_available_catalogs(self):
        assert_is_instance(catalogs.list_catalogs(), str)
        assert_in('Available catalogs in astropop:', catalogs.list_catalogs())
        assert_true(catalogs.list_catalogs.__doc__.endswith(
            'Notes\n-----\n' + catalogs.list_catalogs()))
        assert_is(catalogs.get_catalog('ucac4'), catalogs.UCAC4Catalog)
        with pytest.raises(KeyError, match='Unknown catalog'):
            catalogs.get_catalog('nonexistent_catalog')

    def test_query_fail(self):
        with pytest.raises(EmptyCatalogError,
                           match='No sources found in'):
            catalogs.vsx('HD 674', '0.5 arcsec')

    def test_create_with_class(self):
        cat = catalogs.UCAC4Catalog('HD 674', '0.5 arcsec')
        assert_equal(cat.name, 'ucac4')
        assert_equal(cat.description, 'UCAC4 Catalogue (Zacharias+, 2012)')
        assert_equal(cat.used_backend, 'vizier')
        assert_in('ucac4', cat.help())

    def test_ucac5_coordinates_and_photometry(self):
        cat = catalogs.ucac5(hd674_coords[-1], '5 arcsec', band='J')
        assert_greater(len(cat), 0)
        assert_less(cat.skycoord().separation(hd674_coords[-1]).min().arcsec, 5)
        assert_true(np.any(np.isfinite(cat.magnitude('J').nominal)))
        assert_true(all(identifier.startswith('Gaia ')
                        for identifier in cat.sources_id()))

    def test_registered_catalog_classes_are_complete(self):
        for expected_name in (
            'allwise', 'apass9', 'apass10', 'denis', 'gaia_syntphot', 'gaiadr3',
            'gsc242', 'hip', 'ps1', 'sdss16', 'simbad', 'skymapper',
            'twomass', 'tycho2', 'ucac4', 'ucac5', 'vsx', 'wise'
        ):
            assert_in(expected_name, catalogs.CATALOGS)
            cls = catalogs.CATALOGS[expected_name]
            assert_equal(cls.name, expected_name)
            assert_greater(len(cls.backends), 0)
            assert_in(expected_name, cls.help())
        assert_not_in('rPSf', catalogs.SkyMapperCatalog.vizier_columns)
        assert_not_in('uPSF', catalogs.SkyMapperCatalog.vizier_columns)

    @pytest.mark.parametrize('band, expect_mags', [
        (None, []),
        (['V'], ['Vmag', 'e_Vmag']),
        ('all', ['Jmag', 'Hmag', 'Kmag', 'Bmag', 'Vmag', 'gmag', 'rmag', 'imag',
                 'e_Jmag', 'e_Hmag', 'e_Kmag', 'e_Bmag', 'e_Vmag', 'e_gmag',
                 'e_rmag', 'e_imag']),
    ])
    def test_vizier_requests_only_selected_band_columns(
        self, monkeypatch, band, expect_mags
    ):
        from astropop.catalogs.backends import vizier as vizier_backend

        vizier_calls = []

        class FakeVizier:
            def __init__(self, **kwargs):
                vizier_calls.append(kwargs)
                self.ROW_LIMIT = 50

            def __call__(self, *args, **kwargs):
                return self.__class__(*args, **kwargs)

            def query_region(self, center, radius):
                table = Table({'UCAC4': ['001-000001'], 'EpRA': [2000.0]})
                table['RAJ2000'] = [20.0] * u.deg
                table['DEJ2000'] = [-2.0] * u.deg
                table['pmRA'] = [0.0] * u.mas / u.yr
                table['pmDE'] = [0.0] * u.mas / u.yr
                for col in expect_mags:
                    table[col] = [12.0] * u.mag
                return [table]

        monkeypatch.setattr(vizier_backend, 'Vizier', FakeVizier())
        vizier_calls.clear()
        catalogs.ucac4((20.0, -2.0), '1 arcmin', band=band)
        expected = ['+_r', 'UCAC4', 'RAJ2000', 'DEJ2000', 'pmRA', 'pmDE', 'EpRA',
                    *expect_mags]
        assert_equal(vizier_calls[0]['columns'], expected)

    def test_vizier_masked_fill_values_missing_err_and_unitless(
        self, monkeypatch
    ):
        from astropop.catalogs.backends import VizierBackend, vizier as vizier_backend

        class NoMagErrCatalog(SurveyCatalog):
            name = 'nomagerr'
            available_filters_doc = {'V': 'Visual'}
            backends = (VizierBackend('example'),)
            vizier_columns = ('+_r', 'ID', 'RA', 'DE', 'PMRA', 'PMDE')
            ra_column = 'RA'
            dec_column = 'DE'
            pm_ra_column = 'PMRA'
            pm_dec_column = 'PMDE'
            err_mag_column = None
            id_columns = ('ID',)

        table = Table({'ID': ['S1', 'S2']})
        table['RA'] = [10.0, 10.1]
        table['DE'] = [-5.0, -5.1]
        table['PMRA'] = MaskedColumn([1e20, 4.0], mask=[True, False],
                                     fill_value=1e20)
        table['PMDE'] = MaskedColumn([1e20, -2.0], mask=[True, False],
                                     fill_value=1e20)
        table['Vmag'] = MaskedColumn([12.5, 1e20], mask=[False, True],
                                     fill_value=1e20)

        class FakeVizier:
            def __init__(self, **kwargs):
                self.ROW_LIMIT = 50

            def query_region(self, center, radius):
                return [table]

        monkeypatch.setattr(vizier_backend, 'Vizier', FakeVizier)
        cat = NoMagErrCatalog((10.0, -5.0), '1 arcmin')
        sk = cat.skycoord()
        assert_true(np.isnan(sk.pm_ra_cosdec.value[0]))
        assert_almost_equal(sk.pm_ra_cosdec.value[1], 4.0)
        mag = cat.magnitude('V')
        assert_almost_equal(mag.nominal[0], 12.5)
        assert_true(np.isnan(mag.nominal[1]))
        assert_almost_equal(mag.std_dev, [0.0, 0.0])

    def test_catalog_class_identity_and_aliases(self, monkeypatch):
        from astropop.catalogs.backends import vizier as vizier_backend

        assert_is(catalogs.ucac4, catalogs.UCAC4Catalog)
        assert_equal(catalogs.UCAC4Catalog.available_backends(), ('vizier', 'gavo'))

        class FakeVizier:
            def __init__(self, **kwargs):
                self.ROW_LIMIT = 50

            def query_region(self, center, radius):
                table = Table({'UCAC4': ['001-000001'], 'EpRA': [2000.0]})
                table['RAJ2000'] = [20.0] * u.deg
                table['DEJ2000'] = [-2.0] * u.deg
                table['pmRA'] = [0.0] * u.mas / u.yr
                table['pmDE'] = [0.0] * u.mas / u.yr
                return [table]

        monkeypatch.setattr(vizier_backend, 'Vizier', FakeVizier)
        cat = catalogs.ucac4((20.0, -2.0), '1 arcmin', band=None)
        assert_true(isinstance(cat, catalogs.UCAC4Catalog))

    def test_vizier_masked_epochs_and_ids_edge_cases(self, monkeypatch):
        from astropop.catalogs.backends import VizierBackend, vizier as vizier_backend

        class MaskedEpIdCatalog(SurveyCatalog):
            name = 'masked_ep_id'
            backends = (VizierBackend('example'),)
            vizier_columns = ('+_r', 'ID', 'RA', 'DE', 'EP')
            ra_column = 'RA'
            dec_column = 'DE'
            epoch_columns = ('EP',)
            epoch_format = 'jyear'
            id_columns = ('ID',)
            id_prepend = 'EX'

        table = Table()
        table['ID'] = MaskedColumn(['A1', 'masked'], mask=[False, True])
        table['RA'] = [10.0, 10.1] * u.deg
        table['DE'] = [-5.0, -5.1] * u.deg
        table['EP'] = MaskedColumn([2005.0, 1e20], mask=[False, True],
                                   fill_value=1e20)

        class FakeVizier:
            def __init__(self, **kwargs):
                self.ROW_LIMIT = 50

            def query_region(self, center, radius):
                return [table]

        monkeypatch.setattr(vizier_backend, 'Vizier', FakeVizier)
        cat = MaskedEpIdCatalog((10.0, -5.0), '1 arcmin', band=None)
        assert_equal(cat.sources_id(), ['EX A1', ''])
        obstime = cat.skycoord().obstime
        assert_almost_equal(obstime.jyear[0], 2005.0)
        assert_true(bool(obstime.mask[1]))

        # All-masked numeric epoch and missing ids degrade gracefully.
        table['EP'] = MaskedColumn([1e20, 1e20], mask=[True, True], fill_value=1e20)

        class NoIdsCatalog(SurveyCatalog):
            name = 'noids'
            backends = (VizierBackend('example'),)
            vizier_columns = ('+_r', 'RA', 'DE', 'EP')
            ra_column = 'RA'
            dec_column = 'DE'
            epoch_columns = ('EP',)
            epoch_format = 'jyear'

        cat_no_ids = NoIdsCatalog((10.0, -5.0), '1 arcmin', band=None)
        assert_equal(cat_no_ids.sources_id(), ['', ''])
        assert_is_none(cat_no_ids.skycoord().obstime)

        # Multi-column ID with a masked component yields empty string cleanly.
        class MultiIdCatalog(SurveyCatalog):
            name = 'multi_id'
            backends = (VizierBackend('example'),)
            vizier_columns = ('+_r', 'P1', 'P2', 'RA', 'DE')
            ra_column = 'RA'
            dec_column = 'DE'
            id_columns = ('P1', 'P2')
            id_prepend = 'MC'
            id_separator = '-'

        table['P1'] = MaskedColumn([1, 2], mask=[False, True])
        table['P2'] = MaskedColumn([3, 4], mask=[False, False])
        cat_multi = MultiIdCatalog((10.0, -5.0), '1 arcmin', band=None)
        assert_equal(cat_multi.sources_id(), ['MC 1-3', ''])

    def test_list_catalogs_sorted_and_unicode_help(self, monkeypatch):
        import re
        from astropop.catalogs.backends import VizierBackend, vizier as vizier_backend

        text = catalogs.list_catalogs()
        names = re.findall(r'^    ``([^`]+)``:', text, flags=re.MULTILINE)
        assert_equal(names, sorted(names))
        assert_greater(len(names), 0)

        class UnicodeCatalog(SurveyCatalog):
            name = 'utf8_cat'
            description = 'Catálogo α–ω'
            bibcode = '2025test'
            backends = (VizierBackend('example'),)
            vizier_columns = ('+_r', 'ID', 'RA', 'DE')
            ra_column = 'RA'
            dec_column = 'DE'
            id_columns = ('ID',)

        class FakeVizier:
            def __init__(self, **kwargs):
                self.ROW_LIMIT = 50

            def query_region(self, center, radius):
                table = Table({'ID': ['S1']})
                table['RA'] = [10.0] * u.deg
                table['DE'] = [-5.0] * u.deg
                return [table]

        monkeypatch.setattr(vizier_backend, 'Vizier', FakeVizier)
        cat = UnicodeCatalog((10.0, -5.0), '1 arcmin', band=None)
        assert_in('Catálogo α–ω', cat.help())

    def test_vizier_string_mag_err_no_id_col_string_epoch_and_mag_cols(
        self, monkeypatch
    ):
        from astropop.catalogs.backends import VizierBackend, vizier as vizier_backend

        class StrEdgeCatalog(SurveyCatalog):
            name = 'str_edge'
            available_filters_doc = {'V': 'Visual'}
            backends = (VizierBackend('example'),)
            vizier_columns = ('+_r', 'RA', 'DE', 'EP')
            ra_column = 'RA'
            dec_column = 'DE'
            epoch_columns = ('EP',)
            epoch_format = 'iso'
            id_prepend = 'EX'

        table = Table()
        table['RA'] = [10.0, 10.1] * u.deg
        table['DE'] = [-5.0, -5.1] * u.deg
        table['EP'] = ['2015-05-01', '2016-06-01']
        table['Vmag'] = [12.0, 13.0] * u.mag
        table['e_Vmag'] = MaskedColumn(['0.04', 'masked'], mask=[False, True])

        class FakeVizier:
            def __init__(self, **kwargs):
                self.ROW_LIMIT = 50

            def query_region(self, center, radius):
                return [table]

        monkeypatch.setattr(vizier_backend, 'Vizier', FakeVizier)
        cat = StrEdgeCatalog((10.0, -5.0), '1 arcmin', band='V')
        assert_equal(cat._get_mag_columns(), ['Vmag', 'e_Vmag'])
        assert_equal(cat.sources_id(), ['', ''])
        assert_almost_equal(cat.skycoord().obstime.jyear,
                            Time(['2015-05-01', '2016-06-01'],
                                 format='iso').jyear)
        mag = cat.magnitude('V')
        assert_almost_equal(mag.std_dev[0], 0.04)
        assert_true(np.isnan(mag.std_dev[1]))


class Test_Vizier_UCAC4:
    hd674_mags = {
        'J': [10.157, 0.02],
        'H': [10.083, 0.02],
        'K': [10.029, 0.02],
        'B': [10.752, 0.01],
        'V': [10.597, 0.07],
        'i': [10.688, 0.01]
    }

    def test_ucac4_creation_errors(self):
        # Need arguments
        with pytest.raises(TypeError):
            catalogs.ucac4()
        with pytest.raises(TypeError):
            catalogs.ucac4('test')

        with pytest.raises(ValueError, match='Filter None not available.'):
            catalogs.ucac4('Sirius', '0.05d', band='None')
        # Filter None should pass, no mag data
        catalogs.ucac4('Sirius', '0.05d', None)

    def test_ucac4_creation_filters(self):
        c = catalogs.ucac4(hd674_coords[0], '0.05d')

        assert_equal(c.sources_id()[0], 'UCAC4 179-000175')
        for k, v in self.hd674_mags.items():
            assert_almost_equal(c.mag_list(k)[0], v)

    @pytest.mark.parametrize('radius', search_radius)
    @pytest.mark.parametrize('center', sirius_coords)
    def test_ucac4_query_input_types(self, center, radius):
        c = catalogs.ucac4(center, radius, band='V')

        assert_equal(c.sources_id()[0], 'UCAC4 367-016700')
        assert_almost_equal(c.ra_dec_list()[0], [101.28715, -16.7161158], decimal=5)
        assert_almost_equal(c.mag_list('V')[0], [-1.440, 0.0])

    def test_ucac4_properties_types(self):
        s = catalogs.ucac4(sirius_coords[0], search_radius[0], band='V')

        assert_is_instance(s.sources_id(), np.ndarray)
        assert_equal(s.sources_id().shape, (len(s)))
        assert_is_instance(s.skycoord(), SkyCoord)
        assert_is_instance(s.magnitude('V'), QFloat)
        assert_is_instance(s.ra_dec_list(), np.ndarray)
        assert_equal(s.ra_dec_list().shape, (len(s), 2))
        assert_is_instance(s.mag_list('V'), np.ndarray)
        assert_equal(s.mag_list('V').shape, (len(s), 2))

    def test_ucac4_help(self):
        help = catalogs.ucac4('hd 674', '10 arcsec').help()
        assert_equal(help[:5], 'ucac4')
        assert_in('Available filters are:', help)
        for i in self.hd674_mags.keys():
            assert_in(f'  - {i}:', help)

    def test_ucac4_properties(self):
        s = catalogs.ucac4(sirius_coords[0], search_radius[0], band=['V'])
        assert_equal(s.available_filters,
                     ['J', 'H', 'K', 'B', 'V', 'g', 'r', 'i'])
        assert_equal(s.name, 'ucac4')
        assert_is_instance(s.center, SkyCoord)
        assert_is_instance(s.radius, Angle)
        assert_equal(s.filters, ['V'])


class Test_Vizier_APASS9:
    hd674_mags = {
        'B': [10.775, 0.031],
        'V': [10.626, 0.043],
        "g_": [10.783, 0.104],
        "r_": [10.675, 0.047],
        "i_": [10.726, 0.077]
    }

    def test_apass9_creation_errors(self):
        # Need arguments
        with pytest.raises(TypeError):
            catalogs.apass9()
        with pytest.raises(TypeError):
            catalogs.apass9('test')

        with pytest.raises(ValueError, match='Filter None not available.'):
            catalogs.apass9('Sirius', '0.05d', band='None')
        # Filter None should pass, no mag data
        catalogs.apass9('Sirius', '0.05d', None)

    @pytest.mark.parametrize('radius', search_radius)
    @pytest.mark.parametrize('center', hd674_coords)
    def test_apass9_query_input_types(self, center, radius):
        c = catalogs.apass9(center, radius, band='V')

        assert_equal(c.sources_id()[0], '')
        assert_almost_equal(c.ra_dec_list()[0], [2.716748, -54.290647], decimal=5)
        assert_almost_equal(c.mag_list('V')[0], [10.626, 0.043])

    def test_apass9_creation_filters(self):
        c = catalogs.apass9(hd674_coords[0], '0.05d')

        assert_equal(c.sources_id()[0], '')
        for k, v in self.hd674_mags.items():
            assert_almost_equal(c.mag_list(k)[0], v)

    def test_apass9_properties_types(self):
        s = catalogs.apass9(hd674_coords[0], search_radius[0], band='V')

        assert_is_instance(s.sources_id(), np.ndarray)
        assert_equal(s.sources_id().shape, (len(s)))
        assert_is_instance(s.skycoord(), SkyCoord)
        assert_is_instance(s.magnitude('V'), QFloat)
        assert_is_instance(s.ra_dec_list(), np.ndarray)
        assert_equal(s.ra_dec_list().shape, (len(s), 2))
        assert_is_instance(s.mag_list('V'), np.ndarray)
        assert_equal(s.mag_list('V').shape, (len(s), 2))

    def test_apass9_help(self):
        help = catalogs.apass9('hd 674', '10 arcsec').help()
        assert_equal(help[:6], 'apass9')
        assert_in('Available filters are:', help)
        for i in self.hd674_mags.keys():
            assert_in(f'  - {i}:', help)

    def test_apass9_properties(self):
        s = catalogs.apass9(hd674_coords[0], search_radius[0], band=['V'])
        assert_equal(s.available_filters,
                     ['B', 'V', "g_", "r_", "i_"])
        assert_equal(s.name, 'apass9')
        assert_is_instance(s.center, SkyCoord)
        assert_is_instance(s.radius, Angle)
        assert_equal(s.filters, ['V'])


class Test_Vizier_GSC242:
    hd674_mags = {
        'G': [10.551350, 0.000404],
        'Bj': [np.nan, np.nan],
        'Fpg': [np.nan, np.nan],
        'Epg': [np.nan, np.nan],
        'Npg': [np.nan, np.nan],
        'U': [np.nan, np.nan],
        'B': [10.775, 0.031],
        'V': [10.626, 0.043],
        'u': [11.902, 0.014],
        'g': [10.783, 0.104],
        'r': [10.675, 0.047],
        'i': [10.726, 0.077],
        'z': [10.840, 0.007],
        'y': [np.nan, np.nan],
        'J': [11.055, 0.00],
        'H': [10.083, 0.022],
        'Ks': [10.313, 0.001],
        'Z': [np.nan, np.nan],
        'Y': [np.nan, np.nan],
        'W1': [10.026, 0.023],
        'W2': [10.044, 0.020],
        'W3': [10.043, 0.051],
        'W4': [8.522, np.nan],
        'FUV': [16.229, 0.031],
        'NUV': [13.755, 0.007]
    }

    def test_gsc242_creation_errors(self):
        # Need arguments
        with pytest.raises(TypeError):
            catalogs.gsc242()
        with pytest.raises(TypeError):
            catalogs.gsc242('test')

        with pytest.raises(ValueError, match='Filter None not available.'):
            catalogs.gsc242('Sirius', '0.05d', band='None')
        # Filter None should pass, no mag data
        catalogs.gsc242('Sirius', '0.05d', None)

    @pytest.mark.parametrize('radius', search_radius)
    @pytest.mark.parametrize('center', hd674_coords)
    def test_gsc242_query_input_types(self, center, radius):
        c = catalogs.gsc242(center, radius, band='V')

        assert_equal(c.sources_id()[0], 'GSC2 S17J000168')
        assert_almost_equal(c.ra_dec_list()[0], [2.7168074, -54.2906086], decimal=5)
        assert_almost_equal(c.mag_list('V')[0], [10.626, 0.043])

    def test_gsc242_creation_filters(self):
        c = catalogs.gsc242(hd674_coords[0], '0.05d')

        assert_equal(c.sources_id()[0], 'GSC2 S17J000168')
        for k, v in self.hd674_mags.items():
            assert_almost_equal(c.mag_list(k)[0], v, decimal=3)

    def test_gsc242_properties_types(self):
        s = catalogs.gsc242(hd674_coords[0], search_radius[0], band='V')

        assert_is_instance(s.sources_id(), np.ndarray)
        assert_equal(s.sources_id().shape, (len(s)))
        assert_is_instance(s.skycoord(), SkyCoord)
        assert_is_instance(s.magnitude('V'), QFloat)
        assert_is_instance(s.ra_dec_list(), np.ndarray)
        assert_equal(s.ra_dec_list().shape, (len(s), 2))
        assert_is_instance(s.mag_list('V'), np.ndarray)
        assert_equal(s.mag_list('V').shape, (len(s), 2))

    def test_gsc242_help(self):
        help = catalogs.gsc242('hd 674', '10 arcsec').help()
        assert_equal(help[:6], 'gsc242')
        assert_in('Available filters are:', help)
        for i in self.hd674_mags.keys():
            assert_in(f'  - {i}:', help)

    def test_gsc242_properties(self):
        s = catalogs.gsc242(hd674_coords[0], search_radius[0], band=['V'])
        assert_equal(s.available_filters,
                     ['G', 'RP', 'BP', 'Bj', 'Fpg', 'Epg', 'Npg', 'U', 'B', 'V', 'u',
                      'g', 'r', 'i', 'z', 'y', 'J', 'H', 'Ks', 'Z', 'Y', 'W1', 'W2',
                      'W3', 'W4', 'FUV', 'NUV'])
        assert_equal(s.name, 'gsc242')
        assert_is_instance(s.center, SkyCoord)
        assert_is_instance(s.radius, Angle)
        assert_equal(s.filters, ['V'])


class Test_VSXVizierCatalog:
    def test_vsx_creation_errors(self):
        # Need arguments
        with pytest.raises(TypeError):
            catalogs.vsx()
        with pytest.raises(TypeError):
            catalogs.vsx('test')

        with pytest.raises(ValueError, match='No filters available'):
            catalogs.vsx('Sirius', '0.05d', band='None')
        # Filter None should pass, no mag data
        catalogs.vsx('Sirius', '0.05d', None)

    def test_vsx_creation_filters(self):
        with pytest.raises(ValueError, match='No filters available'):
            catalogs.vsx('Sirius', '0.05d', band='V')

        # none and all should pass
        catalogs.vsx('Sirius', '0.05d', band=None)
        catalogs.vsx('Sirius', '0.05d', band='all')

    def test_vsx_properties_types(self):
        s = catalogs.vsx('RMC 40', search_radius[0])

        assert_is_instance(s.sources_id(), np.ndarray)
        assert_equal(s.sources_id().shape, (len(s)))
        assert_is_instance(s.skycoord(), SkyCoord)
        assert_is_instance(s.ra_dec_list(), np.ndarray)
        assert_equal(s.ra_dec_list().shape, (len(s), 2))

        # since no filters are available
        with pytest.raises(ValueError, match=' no photometric information.'):
            s.magnitude('V')
        with pytest.raises(ValueError, match=' no photometric information.'):
            s.mag_list('V')

    def test_vsx_getting_ids(self):
        s = catalogs.vsx('RMC 40', '10 arcsec')

        assert_equal(s.sources_id()[0], 'VSX 234935')
        assert_equal(s['Name'][0], 'SMC V2018')

    def test_vsx_help(self):
        help = catalogs.vsx('RMC 40', '10 arcsec').help()
        assert_equal(help[:3], 'vsx')
        assert_in("This catalog has no photometric information.", help)

    def test_vsx_properties(self):
        s = catalogs.vsx('RMC 40', '10 arcsec')
        assert_equal(s.available_filters, [])
        assert_equal(s.name, 'vsx')
        assert_is_instance(s.center, SkyCoord)
        assert_is_instance(s.radius, Angle)
        assert_equal(s.filters, [])


class Test_2MASSVizierSourcesCatalog:
    hd674_mags = {
        'J': [10.157, 0.021],
        'H': [10.083, 0.022],
        'K': [10.029, 0.021]
    }

    def test_twomass_creation_errors(self):
        # Need arguments
        with pytest.raises(TypeError):
            catalogs.twomass()
        with pytest.raises(TypeError):
            catalogs.twomass('test')

        with pytest.raises(ValueError, match='Filter None not available.'):
            catalogs.twomass('Sirius', '0.05d', band='None')
        # Filter None should pass, no mag data
        catalogs.twomass('Sirius', '0.05d', None)

    def test_twomass_creation_filters(self):
        c = catalogs.twomass(hd674_coords[0], '0.05d')

        assert_equal(c.sources_id()[0], '2MASS 00105201-5417264')
        for k, v in self.hd674_mags.items():
            assert_almost_equal(c.mag_list(k)[0], v)

    @pytest.mark.parametrize('radius', search_radius)
    @pytest.mark.parametrize('center', sirius_coords)
    def test_twomass_query_input_types(self, center, radius):
        c = catalogs.twomass(center, radius, band='J')

        assert_equal(c.sources_id()[0], '2MASS 06450887-1642566')
        assert_almost_equal(c.ra_dec_list()[0], [101.286999, -16.715742], decimal=5)
        assert_almost_equal(c.mag_list('J')[0], [-1.391, 0.109])

    def test_twomass_properties_types(self):
        s = catalogs.twomass(sirius_coords[0], search_radius[0], band='J')

        assert_is_instance(s.sources_id(), np.ndarray)
        assert_equal(s.sources_id().shape, (len(s)))
        assert_is_instance(s.skycoord(), SkyCoord)
        assert_is_instance(s.magnitude('J'), QFloat)
        assert_is_instance(s.ra_dec_list(), np.ndarray)
        assert_equal(s.ra_dec_list().shape, (len(s), 2))
        assert_is_instance(s.mag_list('J'), np.ndarray)
        assert_equal(s.mag_list('J').shape, (len(s), 2))

    def test_twomass_help(self):
        help = catalogs.twomass('hd 674', '10 arcsec').help()
        assert_equal(help[:7], 'twomass')
        assert_in('Available filters are:', help)
        for i in self.hd674_mags.keys():
            assert_in(f'  - {i}:', help)

    def test_twomass_properties(self):
        s = catalogs.twomass('hd 674', '10 arcsec')
        assert_equal(s.available_filters, ['J', 'H', 'K'])
        assert_equal(s.name, 'twomass')
        assert_is_instance(s.center, SkyCoord)
        assert_is_instance(s.radius, Angle)
        assert_equal(s.filters, ['J', 'H', 'K'])


class Test_Vizier_DENIS:
    @staticmethod
    def _make_denis_table():
        table = Table()
        table['_r'] = [0.0411, 0.0496]
        table['DENIS'] = ['J001035.3-541751', 'J001032.0-541650']
        table['RAJ2000'] = [2.647356, 2.633519] * u.deg
        table['DEJ2000'] = [-54.297653, -54.280745] * u.deg
        table['ObsJD'] = [2451422.710949, 2451422.711000] * u.d
        table['Iflg'] = np.array([0, 0], dtype=np.int16)
        table['Jflg'] = ['0000', '0000']
        table['Kflg'] = ['', '0000']
        table['q_Imag'] = np.array([100, 100], dtype=np.int16)
        table['q_Jmag'] = np.array([100, 100], dtype=np.int16)
        table['q_Kmag'] = MaskedColumn([0, 100], mask=[True, False],
                                       dtype=np.int16)
        table['Imag'] = [18.158, 14.0] * u.mag
        table['e_Imag'] = [0.18, 0.05] * u.mag
        table['Jmag'] = [16.474, 12.853] * u.mag
        table['e_Jmag'] = [0.25, 0.07] * u.mag
        table['Kmag'] = MaskedColumn([1e20, 12.450], mask=[True, False],
                                     unit=u.mag, fill_value=1e20)
        table['e_Kmag'] = MaskedColumn([1e20, 0.11], mask=[True, False],
                                       unit=u.mag, fill_value=1e20)
        return table

    def test_denis_catalog_loading_and_photometry(self, monkeypatch):
        table = self._make_denis_table()
        vizier_calls = []

        class FakeVizier:
            def __init__(self, **kwargs):
                vizier_calls.append(kwargs)
                self.ROW_LIMIT = 50

            def query_region(self, center, radius):
                return [table]

        from astropop.catalogs.backends import vizier as vizier_backend
        monkeypatch.setattr(vizier_backend, 'Vizier', FakeVizier)

        cat = catalogs.denis((2.647, -54.297), '0.05 deg')
        assert_equal(cat.name, 'denis')
        assert_true(isinstance(cat, catalogs.denis))
        assert_equal(cat.available_filters, ['I', 'J', 'K'])
        assert_equal(cat.filters, ['I', 'J', 'K'])
        assert_equal(
            cat.sources_id(),
            ['DENIS J001035.3-541751', 'DENIS J001032.0-541650'],
        )
        assert_almost_equal(
            cat.ra_dec_list(),
            [[2.647356, -54.297653], [2.633519, -54.280745]],
            decimal=6,
        )
        assert_almost_equal(cat.skycoord().obstime.jd, [2451422.710949, 2451422.711])
        assert_almost_equal(cat.mag_list('I')[0], [18.158, 0.18], decimal=3)
        assert_almost_equal(cat.mag_list('J')[1], [12.853, 0.07], decimal=3)
        assert_true(np.isnan(cat.magnitude('K').nominal[0]))
        assert_true(np.isnan(cat.magnitude('K').std_dev[0]))
        assert_almost_equal(cat.mag_list('K')[1], [12.450, 0.11], decimal=3)

        help_txt = catalogs.denis.help()
        assert_equal(cat.backends[0].table, 'B/denis/denis')
        assert_in('denis: The DENIS database', help_txt)
        for band in ('I', 'J', 'K'):
            assert_in(f'  - {band}:', help_txt)

        vizier_calls.clear()
        catalogs.denis((2.647, -54.297), '0.05 deg', band=['I', 'J'])
        assert_equal(vizier_calls[0]['catalog'], 'B/denis/denis')
        assert_equal(
            vizier_calls[0]['columns'][-4:],
            ['Imag', 'Jmag', 'e_Imag', 'e_Jmag'],
        )
        assert_not_in('Kmag', vizier_calls[0]['columns'])

        vizier_calls.clear()
        cat_nomag = catalogs.denis((2.647, -54.297), '0.05 deg', band=None)
        assert_equal(cat_nomag.filters, [])
        assert_is_none(cat_nomag._mags_table)
        assert_not_in('Imag', vizier_calls[0]['columns'])

        with pytest.raises(ValueError, match='Filter Z not available'):
            catalogs.denis((2.647, -54.297), '0.05 deg', band='Z')


class Test_Vizier_NewCatalogs:
    def test_ps1_catalog_mocked(self, monkeypatch):
        table = Table()
        table['_r'] = [0.016]
        table['objID'] = np.array([87951013001583257], dtype=np.int64)
        table['RAJ2000'] = [101.30011305] * u.deg
        table['DEJ2000'] = [-16.70592402] * u.deg
        table['Epoch'] = [56174.68027778] * u.d
        table['Qual'] = np.array([53], dtype=np.int16)
        table['Ns'] = np.array([3], dtype=np.int16)
        table['Nd'] = np.array([14], dtype=np.int16)
        table['imag'] = [14.4616] * u.mag
        table['e_imag'] = [0.012] * u.mag
        table['gmag'] = MaskedColumn([1e20], mask=[True], unit=u.mag,
                                     fill_value=1e20)
        table['e_gmag'] = MaskedColumn([1e20], mask=[True], unit=u.mag,
                                       fill_value=1e20)

        class FakeVizier:
            def __init__(self, **kwargs):
                self.ROW_LIMIT = 50

            def query_region(self, center, radius):
                return [table]

        from astropop.catalogs.backends import vizier as vizier_backend
        monkeypatch.setattr(vizier_backend, 'Vizier', FakeVizier)
        cat = catalogs.ps1((101.3, -16.7), '0.05 deg', band=['g', 'i'])
        assert_equal(cat.sources_id(), ['PS1 87951013001583257'])
        assert_almost_equal(cat.skycoord().obstime.mjd, [56174.68027778])
        assert_true(np.isnan(cat.magnitude('g').nominal[0]))
        assert_almost_equal(cat.mag_list('i')[0], [14.4616, 0.012], decimal=4)
        assert_in('ps1: The Pan-STARRS Release 1', catalogs.ps1.help())

    def test_gaia_syntphot_catalog_mocked(self, monkeypatch):
        table = Table()
        table['_r'] = [5.2e-5]
        table['Source'] = np.array([4923784391133336960], dtype=np.int64)
        table['RA_ICRS'] = [2.716809] * u.deg
        table['DE_ICRS'] = [-54.290607] * u.deg
        table['E(BP/RP)corr'] = [-0.0028]
        table['Vmag'] = [10.596317] * u.mag
        table['Rmag'] = [10.474743] * u.mag

        class FakeVizier:
            def __init__(self, **kwargs):
                self.ROW_LIMIT = 50

            def query_region(self, center, radius):
                return [table]

        from astropop.catalogs.backends import vizier as vizier_backend
        monkeypatch.setattr(vizier_backend, 'Vizier', FakeVizier)
        cat = catalogs.gaia_syntphot((2.7167, -54.2906), '0.1 deg',
                                   band=['V', 'R'])
        assert_equal(cat.sources_id(), ['Gaia DR3 4923784391133336960'])
        assert_almost_equal(cat.skycoord().obstime.jyear, [2016.0])
        assert_almost_equal(cat.magnitude('V').nominal, [10.596317], decimal=5)
        assert_almost_equal(cat.magnitude('R').std_dev, [0.0])

    def test_sdss16_catalog_mocked(self, monkeypatch):
        table = Table()
        table['_r'] = [0.0016]
        table['objID'] = np.array([1237668298202021958], dtype=np.int64)
        table['RA_ICRS'] = [180.000846] * u.deg
        table['DE_ICRS'] = [20.001412] * u.deg
        table['MJD'] = [53469.25] * u.d
        table['mode'] = np.array([3], dtype=np.uint8)
        table['class'] = np.array([6], dtype=np.uint8)
        table['clean'] = np.array([0], dtype=np.uint8)
        table['flags'] = np.array([171603539656714], dtype=np.int64)
        table['gpmag'] = [14.675] * u.mag
        table['e_gpmag'] = [0.024] * u.mag

        class FakeVizier:
            def __init__(self, **kwargs):
                self.ROW_LIMIT = 50

            def query_region(self, center, radius):
                return [table]

        from astropop.catalogs.backends import vizier as vizier_backend
        monkeypatch.setattr(vizier_backend, 'Vizier', FakeVizier)
        cat = catalogs.sdss16((180.0, 20.0), '0.05 deg', band=['g'])
        assert_equal(cat.sources_id(), ['SDSS 1237668298202021958'])
        assert_almost_equal(cat.skycoord().obstime.mjd, [53469.25])
        assert_almost_equal(cat.mag_list('g')[0], [14.675, 0.024], decimal=3)

    def test_hip_catalog_mocked(self, monkeypatch):
        table = Table()
        table['_r'] = [0.0033]
        table['HIP'] = np.array([32349], dtype=np.int32)
        table['RArad'] = [101.28854105] * u.deg
        table['DErad'] = [-16.71314306] * u.deg
        table['pmRA'] = [-546.01] * u.mas / u.yr
        table['pmDE'] = [-1223.07] * u.mas / u.yr
        table['Plx'] = [379.21] * u.mas
        table['e_Plx'] = [1.58] * u.mas
        table['Sn'] = np.array([0], dtype=np.int16)
        table['F2'] = [0.0]
        table['Hpmag'] = [-1.0876] * u.mag
        table['e_Hpmag'] = [0.0024] * u.mag

        class FakeVizier:
            def __init__(self, **kwargs):
                self.ROW_LIMIT = 50

            def query_region(self, center, radius):
                return [table]

        from astropop.catalogs.backends import vizier as vizier_backend
        monkeypatch.setattr(vizier_backend, 'Vizier', FakeVizier)
        cat = catalogs.hip((101.287, -16.716), '1 deg')
        assert_equal(cat.sources_id(), ['HIP 32349'])
        assert_almost_equal(cat.skycoord().obstime.jyear, [1991.25])
        assert_almost_equal(cat.skycoord().pm_ra_cosdec.value[0], -546.01)
        assert_almost_equal(cat.mag_list('Hp')[0], [-1.0876, 0.0024], decimal=4)


class Test_WISEVizierSourcesCatalog:
    hd674_mags = {
        'W1': [10.013, 0.024],
        'W2': [10.038, 0.020],
        'W3': [10.064, 0.046],
        'W4': [9.086, 0.445],
        'J': [10.157, 0.021],
        'H': [10.083, 0.022],
        'K': [10.029, 0.021]
    }

    def test_wise_creation_errors(self):
        # Need arguments
        with pytest.raises(TypeError):
            catalogs.wise()
        with pytest.raises(TypeError):
            catalogs.wise('test')

        with pytest.raises(ValueError, match='Filter None not available.'):
            catalogs.wise('Sirius', '0.05d', band='None')
        # Filter None should pass, no mag data
        catalogs.wise('Sirius', '0.05d', None)

    def test_wise_creation_filters(self):
        c = catalogs.wise(hd674_coords[0], '0.05d')

        assert_equal(c.sources_id()[0], 'WISE J001052.01-541726.2')
        for k, v in self.hd674_mags.items():
            assert_almost_equal(c.mag_list(k)[0], v)

    @pytest.mark.parametrize('radius', search_radius)
    @pytest.mark.parametrize('center', sirius_coords)
    def test_wise_query_input_types(self, center, radius):
        c = catalogs.wise(center, radius, band='W1')

        assert_equal(c.sources_id()[0], 'WISE J064508.27-164302.3')
        assert_almost_equal(c.ra_dec_list()[0], [101.284486, -16.717310], decimal=5)
        assert_almost_equal(c.mag_list('W1')[0], [2.387, 0.059])

    def test_wise_properties_types(self):
        s = catalogs.wise(sirius_coords[0], search_radius[0], band='W1')

        assert_is_instance(s.sources_id(), np.ndarray)
        assert_equal(s.sources_id().shape, (len(s)))
        assert_is_instance(s.skycoord(), SkyCoord)
        assert_is_instance(s.magnitude('W1'), QFloat)
        assert_is_instance(s.ra_dec_list(), np.ndarray)
        assert_equal(s.ra_dec_list().shape, (len(s), 2))
        assert_is_instance(s.mag_list('W1'), np.ndarray)
        assert_equal(s.mag_list('W1').shape, (len(s), 2))

    def test_wise_help(self):
        help = catalogs.wise('hd 674', '10 arcsec').help()
        assert_equal(help[:4], 'wise')
        assert_in('Available filters are:', help)
        for i in self.hd674_mags.keys():
            assert_in(f'  - {i}:', help)

    def test_wise_properties(self):
        s = catalogs.wise('hd 674', '10 arcsec', band=['W1', 'W2', 'W3', 'W4'])
        assert_equal(s.available_filters, ['W1', 'W2', 'W3', 'W4', 'J', 'H', 'K'])
        assert_equal(s.name, 'wise')
        assert_is_instance(s.center, SkyCoord)
        assert_is_instance(s.radius, Angle)
        assert_equal(s.filters, ['W1', 'W2', 'W3', 'W4'])


class Test_AllWISEVizierSourcesCatalog:
    hd674_mags = {
        'W1': [10.026, 0.023],
        'W2': [10.044, 0.020],
        'W3': [10.043, 0.051],
        'W4': [8.522, np.nan],
        'J': [10.157, 0.021],
        'H': [10.083, 0.022],
        'K': [10.029, 0.021]
    }

    def test_allwise_creation_errors(self):
        # Need arguments
        with pytest.raises(TypeError):
            catalogs.allwise()
        with pytest.raises(TypeError):
            catalogs.allwise('test')

        with pytest.raises(ValueError, match='Filter None not available.'):
            catalogs.allwise('Sirius', '0.05d', band='None')
        # Filter None should pass, no mag data
        catalogs.allwise('Sirius', '0.05d', None)

    def test_allwise_creation_filters(self):
        c = catalogs.allwise(hd674_coords[0], '0.05d')

        assert_equal(c.sources_id()[0], 'AllWISE J001052.02-541726.3')
        for k, v in self.hd674_mags.items():
            assert_almost_equal(c.mag_list(k)[0], v)

    @pytest.mark.parametrize('radius', search_radius)
    @pytest.mark.parametrize('center', sirius_coords)
    def test_allwise_query_input_types(self, center, radius):
        c = catalogs.allwise(center, radius, band='W1')

        assert_equal(c.sources_id()[0], 'AllWISE J064508.94-164303.4')
        assert_almost_equal(c.ra_dec_list()[0], [101.2872632, -16.7176349], decimal=5)
        assert_almost_equal(c.mag_list('W1')[0], [1.883, np.nan])

    def test_allwise_properties_types(self):
        s = catalogs.allwise(sirius_coords[0], search_radius[0], band='W1')

        assert_is_instance(s.sources_id(), np.ndarray)
        assert_equal(s.sources_id().shape, (len(s)))
        assert_is_instance(s.skycoord(), SkyCoord)
        assert_is_instance(s.magnitude('W1'), QFloat)
        assert_is_instance(s.ra_dec_list(), np.ndarray)
        assert_equal(s.ra_dec_list().shape, (len(s), 2))
        assert_is_instance(s.mag_list('W1'), np.ndarray)
        assert_equal(s.mag_list('W1').shape, (len(s), 2))

    def test_allwise_help(self):
        help = catalogs.allwise('hd 674', '10 arcsec').help()
        assert_equal(help[:7], 'allwise')
        assert_in('Available filters are:', help)
        for i in self.hd674_mags.keys():
            assert_in(f'  - {i}:', help)

    def test_allwise_properties(self):
        s = catalogs.allwise('hd 674', '10 arcsec', band=['W1', 'W2', 'W3', 'W4'])
        assert_equal(s.available_filters, ['W1', 'W2', 'W3', 'W4', 'J', 'H', 'K'])
        assert_equal(s.name, 'allwise')
        assert_is_instance(s.center, SkyCoord)
        assert_is_instance(s.radius, Angle)
        assert_equal(s.filters, ['W1', 'W2', 'W3', 'W4'])


class Test_Tycho2VizierSourcesCatalog:
    hd674_mags = {
        'BT': [10.809, 0.034],
        'VT': [10.589, 0.037]
    }

    def test_tycho2_creation_errors(self):
        # Need arguments
        with pytest.raises(TypeError):
            catalogs.tycho2()
        with pytest.raises(TypeError):
            catalogs.tycho2('test')

        with pytest.raises(ValueError, match='Filter None not available.'):
            catalogs.tycho2('Sirius', '0.05d', band='None')
        # Filter None should pass, no mag data
        catalogs.tycho2('HD 674', '0.05d', None)

    def test_tycho2_creation_filters(self):
        c = catalogs.tycho2(hd674_coords[0], '0.05d')

        assert_equal(c.sources_id()[0], 'TYC 8464-1386-1')
        for k, v in self.hd674_mags.items():
            assert_almost_equal(c.mag_list(k)[0], v)

    @pytest.mark.parametrize('radius', search_radius)
    @pytest.mark.parametrize('center', hd674_coords)
    def test_tycho2_query_input_types(self, center, radius):
        c = catalogs.tycho2(center, radius, band='VT')

        assert_equal(c.sources_id()[0], 'TYC 8464-1386-1')
        assert_almost_equal(c.ra_dec_list()[0], [2.71675147, -54.29065894],
                            decimal=5)
        assert_almost_equal(c.mag_list('VT')[0], self.hd674_mags['VT'])

    def test_tycho2_properties_types(self):
        s = catalogs.tycho2(hd674_coords[0], search_radius[0], band='VT')

        assert_is_instance(s.sources_id(), np.ndarray)
        assert_equal(s.sources_id().shape, (len(s)))
        assert_is_instance(s.skycoord(), SkyCoord)
        assert_is_instance(s.magnitude('VT'), QFloat)
        assert_is_instance(s.ra_dec_list(), np.ndarray)
        assert_equal(s.ra_dec_list().shape, (len(s), 2))
        assert_is_instance(s.mag_list('VT'), np.ndarray)
        assert_equal(s.mag_list('VT').shape, (len(s), 2))

    def test_tycho2_help(self):
        help = catalogs.tycho2('hd 674', '10 arcsec').help()
        assert_equal(help[:6], 'tycho2')
        assert_in('Available filters are:', help)
        for i in self.hd674_mags.keys():
            assert_in(f'  - {i}:', help)

    def test_tycho2_properties(self):
        s = catalogs.tycho2('hd 674', '10 arcsec', band=['BT', 'VT'])
        assert_equal(s.available_filters, ['BT', 'VT'])
        assert_equal(s.name, 'tycho2')
        assert_is_instance(s.center, SkyCoord)
        assert_is_instance(s.radius, Angle)
        assert_equal(s.filters, ['BT', 'VT'])


class Test_GaiaDR3Unit:
    """Verify the VizieR-backed Gaia DR3 adapter offline with mocked tables."""

    @staticmethod
    def _make_gaia_table():
        table = Table()
        table['_r'] = [0.001, 0.002, 0.003]
        table['DR3Name'] = ['Gaia DR3 1001', 'Gaia DR3 1002', 'Gaia DR3 1003']
        table['Source'] = np.array([4923784391133336960,
                                    4923784391133336961,
                                    4923784391133336962], dtype=np.int64)
        table['RA_ICRS'] = [10.0, 10.01, 10.02] * u.deg
        table['DE_ICRS'] = [-20.0, -20.01, -20.02] * u.deg
        table['pmRA'] = MaskedColumn([6.2, 0.0, -1.5],
                                     mask=[False, True, False],
                                     unit=u.mas / u.yr, fill_value=1e20)
        table['pmDE'] = MaskedColumn([9.6, 0.0, 2.5],
                                     mask=[False, True, False],
                                     unit=u.mas / u.yr, fill_value=1e20)
        table['Gmag'] = MaskedColumn([10.5, 13.0, 16.0],
                                     mask=[False, False, True],
                                     unit=u.mag, fill_value=1e20)
        table['e_Gmag'] = MaskedColumn([0.003, 0.005, 0.0],
                                       mask=[False, False, True],
                                       unit=u.mag, fill_value=1e20)
        table['BPmag'] = MaskedColumn([10.6, 13.4, 0.0],
                                      mask=[False, False, True],
                                      unit=u.mag, fill_value=1e20)
        table['e_BPmag'] = MaskedColumn([0.004, 0.008, 0.0],
                                        mask=[False, False, True],
                                        unit=u.mag, fill_value=1e20)
        table['RPmag'] = MaskedColumn([10.3, 12.6, 0.0],
                                      mask=[False, False, True],
                                      unit=u.mag, fill_value=1e20)
        table['e_RPmag'] = MaskedColumn([0.004, 0.007, 0.0],
                                        mask=[False, False, True],
                                        unit=u.mag, fill_value=1e20)
        table['Plx'] = MaskedColumn([1.62, 0.0, 0.45],
                                    mask=[False, True, False],
                                    unit=u.mas, fill_value=1e20)
        table['e_Plx'] = MaskedColumn([0.02, 0.0, 0.05],
                                      mask=[False, True, False],
                                      unit=u.mas, fill_value=1e20)
        table['RV'] = MaskedColumn([-8.5, 0.0, 12.0],
                                   mask=[False, True, False],
                                   unit=u.km / u.s, fill_value=1e20)
        table['e_RV'] = MaskedColumn([2.1, 0.0, 1.5],
                                     mask=[False, True, False],
                                     unit=u.km / u.s, fill_value=1e20)
        table['VarFlag'] = ['CONSTANT', 'VARIABLE', 'NOT_AVAILABLE']
        table['NSS'] = np.array([0, 3, 1], dtype=np.uint8)
        table['Gal'] = np.array([0, 1, 0], dtype=np.uint8)
        table['QSO'] = np.array([0, 0, 1], dtype=np.uint8)
        table['Dup'] = np.array([0, 1, 0], dtype=np.uint8)
        return table

    def test_alias_and_registry(self):
        assert gaiadr3 is GaiaDR3Catalog
        assert 'gaiadr3' in catalogs.list_catalogs().lower()

    def test_vizier_client_setup_and_extended_fields(self, monkeypatch):
        from astropop.catalogs.backends import vizier as vizier_backend

        vizier_calls = []
        created_clients = []
        table = self._make_gaia_table()

        class FakeVizier:
            def __init__(self, **kwargs):
                vizier_calls.append(kwargs)
                self.ROW_LIMIT = 50
                created_clients.append(self)

            def __call__(self, *args, **kwargs):
                return self.__class__(*args, **kwargs)

            def query_region(self, center, radius):
                return TableList([('I/355/gaiadr3', table)])

        monkeypatch.setattr(vizier_backend, 'Vizier', FakeVizier())
        vizier_calls.clear()
        created_clients.clear()

        cat = GaiaDR3Catalog((10.0, -20.0), '0.1 deg', max_g_mag=12)

        assert_equal(len(vizier_calls), 1)
        assert_equal(vizier_calls[0]['catalog'], 'I/355/gaiadr3')
        assert_equal(vizier_calls[0]['columns'], list(GaiaDR3Catalog._vizier_columns))
        assert_equal(vizier_calls[0]['column_filters'], {'Gmag': '<12'})
        assert_equal(created_clients[0].ROW_LIMIT, -1)

        assert_equal(cat.sources_id(),
                     ['Gaia DR3 1001', 'Gaia DR3 1002', 'Gaia DR3 1003'])
        assert_equal(cat.source_id(),
                     [4923784391133336960, 4923784391133336961, 4923784391133336962])
        assert_equal(cat.source_id().dtype, np.int64)

        # Masked entries become NaN rather than leaking VOTable 1e20 fill values.
        sk = cat.skycoord()
        assert_almost_equal(sk.pm_ra_cosdec.value[0], 6.2)
        assert_true(np.isnan(sk.pm_ra_cosdec.value[1]))
        assert_true(np.isnan(sk.pm_dec.value[1]))

        gmag = cat.magnitude('G')
        assert_almost_equal(gmag.nominal[0], 10.5)
        assert_almost_equal(gmag.std_dev[0], 0.003)
        assert_true(np.isnan(gmag.nominal[2]))
        assert_true(np.isnan(gmag.std_dev[2]))

        plx = cat.parallax()
        assert_equal(str(plx.unit), 'mas')
        assert_almost_equal(plx.nominal[0], 1.62)
        assert_almost_equal(plx.std_dev[0], 0.02)
        assert_true(np.isnan(plx.nominal[1]))
        assert_true(np.isnan(plx.std_dev[1]))

        rv = cat.radial_velocity()
        assert_equal(str(rv.unit), 'km / s')
        assert_almost_equal(rv.nominal[0], -8.5, decimal=4)
        assert_almost_equal(rv.std_dev[0], 2.1, decimal=4)
        assert_true(np.isnan(rv.nominal[1]))

        assert_equal(cat.phot_variable_flag(), [False, True, True])
        assert_equal(cat.non_single_star(), [0, 3, 1])
        assert_equal(cat.non_single_star().dtype, np.int16)
        assert_equal(cat.in_galaxy_candidates(), [False, True, False])
        assert_equal(cat.in_galaxy_candidates().dtype, bool)
        assert_equal(cat.in_qso_candidates(), [False, False, True])
        assert_equal(cat.in_qso_candidates().dtype, bool)
        assert_equal(cat.duplicated_source(), [False, True, False])
        assert_equal(cat.duplicated_source().dtype, bool)

    @pytest.mark.parametrize('band, expected_mag_cols', [
        ('all', ['Gmag', 'e_Gmag', 'BPmag', 'e_BPmag', 'RPmag', 'e_RPmag']),
        (['G'], ['Gmag', 'e_Gmag']),
        (['BP', 'RP'], ['BPmag', 'e_BPmag', 'RPmag', 'e_RPmag']),
        (None, []),
    ])
    def test_requested_photometry_columns(self, monkeypatch, band, expected_mag_cols):
        from astropop.catalogs.backends import vizier as vizier_backend

        vizier_calls = []
        table = self._make_gaia_table()

        class FakeVizier:
            def __init__(self, **kwargs):
                vizier_calls.append(kwargs)
                self.ROW_LIMIT = 50

            def __call__(self, *args, **kwargs):
                return self.__class__(*args, **kwargs)

            def query_region(self, center, radius):
                return TableList([('I/355/gaiadr3', table)])

        monkeypatch.setattr(vizier_backend, 'Vizier', FakeVizier())
        vizier_calls.clear()

        cat = GaiaDR3Catalog((10.0, -20.0), '0.1 deg', band=band)
        expected = [
            *GaiaDR3Catalog._base_pre_columns,
            *expected_mag_cols,
            *GaiaDR3Catalog._base_post_columns,
        ]
        assert_equal(vizier_calls[0]['columns'], expected)
        if band is None:
            assert_equal(cat.filters, [])
        else:
            assert_equal(cat.filters, ['G', 'BP', 'RP'] if band == 'all' else band)

    def test_empty_vizier_result_raises(self, monkeypatch):
        from astropop.catalogs.backends import tap as tap_backend
        from astropop.catalogs.backends import vizier as vizier_backend

        class EmptyVizier:
            def __init__(self, **kwargs):
                self.ROW_LIMIT = 50

            def __call__(self, *args, **kwargs):
                return self.__class__(*args, **kwargs)

            def query_region(self, center, radius):
                return TableList([])

        monkeypatch.setattr(vizier_backend, 'Vizier', EmptyVizier())
        with pytest.raises(EmptyCatalogError, match='No sources found in'):
            GaiaDR3Catalog((10.0, -20.0), '0.1 deg', backend='vizier')
        monkeypatch.setattr(tap_backend, '_query_tap_votable', lambda *a, **kw: Table())
        with pytest.raises(EmptyCatalogError, match='No sources found in'):
            GaiaDR3Catalog((10.0, -20.0), '0.1 deg')

    def test_gaia_find_mirror_forwarding(self, monkeypatch):
        from astropop.catalogs import _online_tools as tools_mod
        from astropop.catalogs.backends import vizier as vizier_backend

        simbad_calls = []
        vizier_calls = []
        table = self._make_gaia_table()

        class FakeSimbad:
            def __init__(self, **kwargs):
                simbad_calls.append(kwargs)

            def __call__(self, *args, **kwargs):
                return self.__class__(*args, **kwargs)

            def query_object(self, name):
                return Table({'ra': [10.0], 'dec': [-20.0]})

        class FakeVizier:
            def __init__(self, **kwargs):
                vizier_calls.append(kwargs)

            def __call__(self, *args, **kwargs):
                return self.__class__(*args, **kwargs)

            def query_region(self, center, radius):
                return TableList([('I/355/gaiadr3', table)])

        class LegacyVizier:
            def __init__(self, *, catalog=None, columns=('*',),
                         column_filters=None):
                self.catalog = catalog
                self.columns = columns
                self.column_filters = column_filters

            def __call__(self, *args, **kwargs):
                return self.__class__(*args, **kwargs)

            def query_region(self, center, radius):
                return TableList([('I/355/gaiadr3', table)])

        monkeypatch.setattr(tools_mod, 'Simbad', FakeSimbad())
        monkeypatch.setattr(vizier_backend, 'Vizier', FakeVizier())
        simbad_calls.clear()
        vizier_calls.clear()

        GaiaDR3Catalog('Sirius', '0.1 deg', find_mirror=True)
        assert_equal(simbad_calls, [{'find_mirror': True}])
        assert_equal(len(vizier_calls), 1)
        assert_true(vizier_calls[0]['find_mirror'] is True)
        assert_equal(vizier_calls[0]['column_filters'], {})

        monkeypatch.setattr(vizier_backend, 'Vizier', LegacyVizier())
        with pytest.warns(UserWarning, match=r'astroquery>=0\.4\.12'):
            GaiaDR3Catalog((10.0, -20.0), '0.1 deg', find_mirror=True)


@pytest.mark.gaia_query
class Test_GaiaDR3:
    def _catalog(self, *args, **kwargs):
        return GaiaDR3Catalog(*args, **kwargs)

    hd674_mags = {
        'G': [10.552819, 0.002775],
        'BP': [10.649535, 0.002934],
        'RP': [10.365023, 0.003826],
    }

    def test_gaiadr3_creation_errors(self):
        # Need arguments
        with pytest.raises(TypeError):
            self._catalog()
        with pytest.raises(TypeError):
            self._catalog('test')

        with pytest.raises(ValueError, match='Filter None not available.'):
            self._catalog('Sirius', '0.05d', band='None')
        # Filter None should pass, no mag data
        self._catalog('Sirius', '0.05d', None)

    def test_gaiadr3_creation_filters(self):
        c = self._catalog(hd674_coords[0], '0.01d')

        assert_equal(c.sources_id()[0], 'Gaia DR3 4923784391133336960')
        for k, v in self.hd674_mags.items():
            assert_almost_equal(c.mag_list(k)[0], v)

    def test_gaiadr3_properties_types(self):
        s = self._catalog(hd674_coords[0], search_radius[0], band='G')

        assert_is_instance(s.sources_id(), np.ndarray)
        assert_equal(s.sources_id().shape, (len(s)))
        assert_is_instance(s.skycoord(), SkyCoord)
        assert_is_instance(s.magnitude('G'), QFloat)
        assert_is_instance(s.ra_dec_list(), np.ndarray)
        assert_equal(s.ra_dec_list().shape, (len(s), 2))
        assert_is_instance(s.mag_list('G'), np.ndarray)
        assert_equal(s.mag_list('G').shape, (len(s), 2))
        # properties only for gaia
        assert_is_instance(s.source_id(), np.ndarray)
        assert_equal(s.source_id().shape, (len(s),))
        assert_equal(s.source_id().dtype, np.int64)
        assert_is_instance(s.parallax(), QFloat)
        assert_is_instance(s.radial_velocity(), QFloat)
        # flags
        assert_is_instance(s.non_single_star(), np.ndarray)
        assert_equal(s.non_single_star().shape, (len(s),))
        assert_equal(s.non_single_star().dtype, np.int16)
        assert_is_instance(s.phot_variable_flag(), np.ndarray)
        assert_equal(s.phot_variable_flag().shape, (len(s),))
        assert_equal(s.phot_variable_flag().dtype, bool)
        assert_is_instance(s.in_galaxy_candidates(), np.ndarray)
        assert_equal(s.in_galaxy_candidates().shape, (len(s),))
        assert_equal(s.in_galaxy_candidates().dtype, bool)
        assert_is_instance(s.in_qso_candidates(), np.ndarray)
        assert_equal(s.in_qso_candidates().shape, (len(s),))
        assert_equal(s.in_qso_candidates().dtype, bool)
        assert_is_instance(s.duplicated_source(), np.ndarray)
        assert_equal(s.duplicated_source().shape, (len(s),))
        assert_equal(s.duplicated_source().dtype, bool)

    def test_gaiadr3_properties(self):
        s = self._catalog(hd674_coords[0], search_radius[0], band=['G'])
        assert_equal(s.available_filters,
                     ['G', 'BP', 'RP'])
        assert_is_instance(s.center, SkyCoord)
        assert_is_instance(s.radius, Angle)
        assert_equal(s.filters, ['G'])

    def test_gaiadr3_sources_limit(self):
        # Verify VizieR ROW_LIMIT=-1 returns dense fields without truncation.
        g = self._catalog((10.684, 41.269), radius='0.1 deg')
        assert_greater(len(g), 2001)

    def test_gaiadr3_max_mag(self):
        s = self._catalog(hd674_coords[0], '1.0 deg',
                          band=['G'], max_g_mag=15)
        # GAIA DR3 has only 741 sources brighter than 15 mag in this radius
        assert_less(len(s), 1000)
        assert_false(np.any(s.magnitude('G').nominal > 15))

    def test_gaiadr3_pm_in_skycoord(self):
        s = self._catalog(hd674_coords[0], '0.1 deg', band=['G'])
        assert_is_instance(s.skycoord().pm_ra_cosdec, u.Quantity)
        assert_is_instance(s.skycoord().pm_dec, u.Quantity)
        assert_almost_equal(s.skycoord().pm_ra_cosdec.value[0],
                            6.221, decimal=3)
        assert_almost_equal(s.skycoord().pm_dec.value[0],
                            9.578, decimal=3)

    def test_gaiadr3_pm_in_get_coordinates(self):
        # HD 674 has measured proper motion; unrelated field sources can have
        # missing values and are unsuitable for this propagation check.
        s = self._catalog(hd674_coords[0], '0.1 deg', band=['G'])[0]
        a = s.get_coordinates()
        target = Time('J2020.0', scale='tt')
        # Catalog coordinates omit distances. ERFA supplies a distance for
        # propagation and warns about it, even with valid proper motions.
        with pytest.warns(ErfaWarning, match='pmsafe.*distance overridden'):
            c = s.get_coordinates(obstime=target)
        elapsed = (target - a.obstime).to(u.yr)
        # Over four years the angular offsets follow the measured motions.
        dra = (c.ra - a.ra) * np.cos(a.dec)
        ddec = c.dec - a.dec
        np.testing.assert_allclose(dra.to_value(u.mas),
                                   (a.pm_ra_cosdec * elapsed).to_value(u.mas),
                                   rtol=1e-4)
        np.testing.assert_allclose(ddec.to_value(u.mas),
                                   (a.pm_dec * elapsed).to_value(u.mas),
                                   rtol=1e-4)


class Test_SMSSDR4:
    hd674_mags = {
        'u': [11.9227, 0.0135],
        'v': [11.1721, 0.0140],
        'g': [10.5768, 0.0110],
        'r': [10.6059, 0.0117],
        'i': [10.7294, 0.0104],
        'z': [10.8096, 0.0119]
    }

    def test_smssdr4_creation_errors(self):
        # Need arguments
        with pytest.raises(TypeError):
            catalogs.skymapper()
        with pytest.raises(TypeError):
            catalogs.skymapper('test')

        with pytest.raises(ValueError, match='Filter None not available.'):
            catalogs.skymapper('Sirius', '0.05d', band='None')
        # Filter None should pass, no mag data
        catalogs.skymapper('HD 674', '0.05d', None)

    def test_smssdr4_creation_filters(self):
        c = catalogs.skymapper(hd674_coords[0], '0.01d')

        assert_equal(c.sources_id()[0], 'SMSS-DR4 503264202')
        for k, v in self.hd674_mags.items():
            assert_almost_equal(c.mag_list(k)[0], v, decimal=3)

    def test_smssdr4_properties_types(self):
        s = catalogs.skymapper(hd674_coords[0], search_radius[0])

        assert_is_instance(s.sources_id(), np.ndarray)
        assert_equal(s.sources_id().shape, (len(s)))
        assert_is_instance(s.skycoord(), SkyCoord)
        for i in ['u', 'v', 'g', 'z', 'r', 'i']:
            assert_is_instance(s.magnitude(i), QFloat)
            assert_is_instance(s.mag_list(i), np.ndarray)
            assert_equal(s.mag_list(i).shape, (len(s), 2))
        assert_is_instance(s.ra_dec_list(), np.ndarray)
        assert_equal(s.ra_dec_list().shape, (len(s), 2))

    def test_skymapper_help(self):
        help = catalogs.skymapper('hd 674', '10 arcsec').help()
        assert_equal(help[:9], 'skymapper')
        assert_in('Available filters are:', help)
        for i in self.hd674_mags.keys():
            assert_in(f'  - {i}:', help)

    def test_skymapper_properties(self):
        s = catalogs.skymapper('hd 674', '10 arcsec',
                             band=['u', 'v', 'g', 'r', 'i', 'z'])
        assert_equal(s.available_filters, ['u', 'v', 'g', 'r', 'i', 'z'])
        assert_equal(s.name, 'skymapper')
        assert_is_instance(s.center, SkyCoord)
        assert_is_instance(s.radius, Angle)
        assert_equal(s.filters, ['u', 'v', 'g', 'r', 'i', 'z'])


def test_missing_catalog_lookup():
    assert not hasattr(catalogs, 'not_a_catalog')
    with pytest.raises(KeyError, match='Unknown catalog'):
        catalogs.get_catalog('not_a_catalog')


def test_simbad_name_resolution_column_formats():
    class Resolver:
        def query_object(self, name):
            return Table({'ra': [101.25], 'dec': [-16.5]})

    result = astroquery_skycoord('Sirius', simbad=Resolver())
    assert_almost_equal(result.ra.degree, 101.25)
    assert_almost_equal(result.dec.degree, -16.5)


def test_simbad_empty_name_resolution():
    class Resolver:
        def query_object(self, name):
            return Table({'ra': [], 'dec': []})

    with pytest.raises(ValueError, match='could not be resolved'):
        astroquery_skycoord('missing object', simbad=Resolver())


def test_simbad_query_id_no_match(monkeypatch):
    from astropop.catalogs import simbad as simbad_mod

    class FakeSimbad:
        def query_region(self, *args, **kwargs):
            return None

    monkeypatch.setattr(simbad_mod, 'Simbad', FakeSimbad)
    assert_equal(simbad_mod._simbad_query_id(10.0, 20.0, '1 arcsec'), '')


def test_simbad_resolve_bytes_center(monkeypatch):
    from astropop.catalogs import simbad as simbad_mod

    class FakeSimbad:
        def __init__(self, **kwargs):
            self.fields = []

        def add_votable_fields(self, *fields):
            self.fields.extend(fields)

        def query_object(self, name):
            assert_equal(name, 'Sirius')
            return Table({'ra': [101.25], 'dec': [-16.5]})

        def query_region(self, center, radius):
            return Table({
                'main_id': ['* alf CMa'],
                'ra': [center.ra.deg],
                'dec': [center.dec.deg],
                'pmra': [0.0],
                'pmdec': [0.0],
                'coo_bibcode': ['bib'],
            })

    monkeypatch.setattr(simbad_mod, 'Simbad', FakeSimbad)
    cat = simbad_mod.SimbadCatalog(b'Sirius', '10 arcsec')
    assert_equal(cat.sources_id(), ['* alf CMa'])
    cat_coord = simbad_mod.SimbadCatalog(
        b'06h45m09s -16d42m58s', '10 arcsec'
    )
    assert_almost_equal(cat_coord.center.ra.deg, 101.2875, decimal=3)


class Test_FindMirror:
    @staticmethod
    def _make_simbad_table():
        table = Table({'main_id': ['* target'],
                       'ra': [20.0], 'dec': [-2.0],
                       'coo_bibcode': ['2007A&A...474..653V']})
        table['pmra'] = [1.0] * u.mas / u.yr
        table['pmdec'] = [2.0] * u.mas / u.yr
        return table

    @staticmethod
    def _make_vizier_table():
        table = Table({'UCAC4': ['001-000001'], 'EpRA': [2000.0]})
        table['RAJ2000'] = [20.0] * u.deg
        table['DEJ2000'] = [-2.0] * u.deg
        table['pmRA'] = [0.0] * u.mas / u.yr
        table['pmDE'] = [0.0] * u.mas / u.yr
        table['Vmag'] = [12.0] * u.mag
        table['e_Vmag'] = [0.05] * u.mag
        return [table]

    def test_supports_and_create_client_helpers(self):
        from astropop.catalogs._online_tools import (
            _create_astroquery_client, _supports_find_mirror)

        class LegacyQuery:
            def __init__(self, timeout=60):
                self.kwargs = {'timeout': timeout}

            def __call__(self, *args, **kwargs):
                return self.__class__(*args, **kwargs)

        class ModernQuery:
            def __init__(self, *, find_mirror=False, timeout=60):
                self.kwargs = {'find_mirror': find_mirror, 'timeout': timeout}

            def __call__(self, *args, **kwargs):
                return self.__class__(*args, **kwargs)

        legacy_singleton = LegacyQuery()
        modern_singleton = ModernQuery()

        assert_false(_supports_find_mirror(LegacyQuery))
        assert_false(_supports_find_mirror(legacy_singleton))
        assert_true(_supports_find_mirror(ModernQuery))
        assert_true(_supports_find_mirror(modern_singleton))
        assert_true(_supports_find_mirror(lambda *, find_mirror=False: find_mirror))

        class CallableWithFindMirror:
            def __call__(self, *, find_mirror=False):
                return find_mirror

        assert_true(_supports_find_mirror(CallableWithFindMirror()))
        assert_false(_supports_find_mirror(42))

        created = _create_astroquery_client(ModernQuery, find_mirror=False, timeout=15)
        assert_equal(created.kwargs, {'find_mirror': False, 'timeout': 15})
        assert_equal(_create_astroquery_client(modern_singleton, find_mirror=True).kwargs,
                     {'find_mirror': True, 'timeout': 60})

        with pytest.warns(UserWarning, match=r'astroquery>=0\.4\.12'):
            fallback = _create_astroquery_client(legacy_singleton, find_mirror=True)
        assert_equal(fallback.kwargs, {'timeout': 60})

    def test_astroquery_skycoord_find_mirror(self, monkeypatch):
        from astropop.catalogs import _online_tools as tools_mod

        calls = []

        class FakeSimbad:
            def __init__(self, *, find_mirror=False):
                calls.append(find_mirror)

            def __call__(self, *args, **kwargs):
                return self.__class__(*args, **kwargs)

            def query_object(self, name):
                assert_equal(name, 'Sirius')
                return Table({'ra': [101.25], 'dec': [-16.5]})

        monkeypatch.setattr(tools_mod, 'Simbad', FakeSimbad())
        calls.clear()

        coords_default = astroquery_skycoord('Sirius')
        coords_mirror = astroquery_skycoord('Sirius', find_mirror=True)
        assert_equal(calls, [False, True])
        assert_almost_equal(coords_mirror.ra.degree, coords_default.ra.degree)

        explicit = FakeSimbad(find_mirror=False)
        calls.clear()
        coords_explicit = astroquery_skycoord('Sirius', simbad=explicit,
                                              find_mirror=True)
        assert_equal(calls, [])
        assert_almost_equal(coords_explicit.dec.degree, -16.5)

    @pytest.mark.parametrize('center', [(20.0, -2.0), 'Sirius'])
    def test_simbad_catalog_find_mirror_single_client(self, monkeypatch, center):
        from astropop.catalogs import simbad as simbad_mod

        calls = []
        region_table = self._make_simbad_table()

        class FakeSimbad:
            tap = None

            def __init__(self, **kwargs):
                calls.append(kwargs)
                self.fields = []

            def __call__(self, *args, **kwargs):
                return self.__class__(*args, **kwargs)

            def add_votable_fields(self, *fields):
                self.fields.extend(fields)

            def query_object(self, name):
                assert_equal(name, 'Sirius')
                assert_equal(self.fields, [])
                return Table({'ra': [20.0], 'dec': [-2.0]})

            def query_region(self, center, radius):
                return region_table

        monkeypatch.setattr(simbad_mod, 'Simbad', FakeSimbad())
        calls.clear()

        cat_default = simbad_mod.SimbadCatalog(center, '1 arcmin')
        cat_mirror = simbad_mod.simbad(center, '1 arcmin', find_mirror=True)
        assert_equal(calls, [{}, {'find_mirror': True}])
        assert_equal(list(cat_default.sources_id()), ['* target'])
        assert_equal(list(cat_mirror.sources_id()), ['* target'])

    def test_simbad_query_id_find_mirror_reuses_client(self, monkeypatch):
        from astropop.catalogs import simbad as simbad_mod

        calls = []

        class FakeSimbad:
            def __init__(self, **kwargs):
                calls.append(kwargs)

            def __call__(self, *args, **kwargs):
                return self.__class__(*args, **kwargs)

            def query_region(self, center, radius):
                return Table({'main_id': ['* alf CMa'], 'ra': [center.ra.deg],
                              'dec': [center.dec.deg]})

            def query_objectids(self, name):
                return Table({'id': ['* alf CMa', 'NAME Sirius']})

        monkeypatch.setattr(simbad_mod, 'Simbad', FakeSimbad())
        calls.clear()

        single = simbad_mod.simbad_query_id(101.287, -16.716, '5s',
                                            find_mirror=True)
        many = simbad_mod.simbad_query_id([101.287, 88.793], [-16.716, 7.407],
                                          '5s', name_order=['NAME'],
                                          find_mirror=True)
        assert_equal(calls, [{'find_mirror': True}, {'find_mirror': True}])
        assert_equal(single, 'alf CMa')
        assert_equal(many, ['Sirius', 'Sirius'])

    def test_vizier_catalog_find_mirror(self, monkeypatch):
        from astropop.catalogs import _online_tools as tools_mod
        from astropop.catalogs.backends import vizier as vizier_backend

        simbad_calls = []
        vizier_calls = []
        vizier_tables = self._make_vizier_table()

        class FakeSimbad:
            def __init__(self, **kwargs):
                simbad_calls.append(kwargs)

            def __call__(self, *args, **kwargs):
                return self.__class__(*args, **kwargs)

            def query_object(self, name):
                return Table({'ra': [20.0], 'dec': [-2.0]})

        class FakeVizier:
            def __init__(self, **kwargs):
                vizier_calls.append(kwargs)

            def __call__(self, *args, **kwargs):
                return self.__class__(*args, **kwargs)

            def query_region(self, center, radius):
                return vizier_tables

        monkeypatch.setattr(tools_mod, 'Simbad', FakeSimbad())
        monkeypatch.setattr(vizier_backend, 'Vizier', FakeVizier())
        simbad_calls.clear()
        vizier_calls.clear()

        coord_cat = catalogs.UCAC4Catalog(
            (20.0, -2.0), '1 arcmin', band=['V'], find_mirror=True)
        named_cat = catalogs.ucac4('Sirius', '1 arcmin', band=['V'],
                                   find_mirror=True)

        assert_equal(simbad_calls, [{'find_mirror': True}])
        assert_equal(len(vizier_calls), 2)
        assert_true(all(call.get('find_mirror') is True for call in vizier_calls))
        assert_equal(list(coord_cat.sources_id()), ['UCAC4 001-000001'])
        assert_equal(list(named_cat.sources_id()), ['UCAC4 001-000001'])

    def test_legacy_astroquery_fallback_warns(self, monkeypatch):
        from astropop.catalogs import _online_tools as tools_mod
        from astropop.catalogs import simbad as simbad_mod
        from astropop.catalogs.backends import vizier as vizier_backend

        simbad_table = self._make_simbad_table()
        vizier_tables = self._make_vizier_table()

        class LegacySimbad:
            tap = None

            def __init__(self, ROW_LIMIT=None, *, timeout=None):
                self.ROW_LIMIT = ROW_LIMIT
                self.timeout = timeout

            def __call__(self, *args, **kwargs):
                return self.__class__(*args, **kwargs)

            def add_votable_fields(self, *fields):
                return

            def query_region(self, center, radius):
                return simbad_table

            def query_objectids(self, name):
                return Table({'id': ['* target']})

        class LegacyVizier:
            def __init__(self, *, columns=('*',), catalog=None,
                         column_filters=None,
                         vizier_server='vizier.cds.unistra.fr'):
                self.columns = columns
                self.catalog = catalog
                self.column_filters = column_filters
                self.VIZIER_SERVER = vizier_server

            def __call__(self, *args, **kwargs):
                return self.__class__(*args, **kwargs)

            def query_region(self, center, radius):
                return vizier_tables

        monkeypatch.setattr(tools_mod, 'Simbad', LegacySimbad())
        monkeypatch.setattr(simbad_mod, 'Simbad', LegacySimbad())
        monkeypatch.setattr(vizier_backend, 'Vizier', LegacyVizier())

        with pytest.warns(UserWarning, match=r'astroquery>=0\.4\.12'):
            s = simbad_mod.SimbadCatalog((20.0, -2.0), '1 arcmin',
                                                find_mirror=True)
        with pytest.warns(UserWarning, match=r'astroquery>=0\.4\.12'):
            obj_id = simbad_mod.simbad_query_id(20.0, -2.0, '1 arcsec',
                                                find_mirror=True)
        with pytest.warns(UserWarning, match=r'astroquery>=0\.4\.12'):
            v = catalogs.ucac4((20.0, -2.0), '1 arcmin', band=['V'],
                             find_mirror=True)

        assert_equal(list(s.sources_id()), ['* target'])
        assert_equal(obj_id, 'target')
        assert_equal(list(v.sources_id()), ['UCAC4 001-000001'])

    def test_gaiadr3_unitless_mag_defaults_to_mag(self):
        from astropop.catalogs.gaia import GaiaDR3Catalog

        table = Table()
        table['Gmag'] = [11.5]
        table['e_Gmag'] = [0.01]
        qmag = GaiaDR3Catalog._filter_magnitudes(table, 'G')
        assert_equal(str(qmag.unit), 'mag')
        assert_almost_equal(qmag.nominal, [11.5])
        assert_almost_equal(qmag.std_dev, [0.01])

        table['Gmag'].unit = u.UnrecognizedUnit('unknown_mag')
        qmag_unknown = GaiaDR3Catalog._filter_magnitudes(table, 'G')
        assert_equal(str(qmag_unknown.unit), 'mag')


class Test_AlternativeBackends:
    @staticmethod
    def _make_votable_bytes(colnames, types, units, rows, infos=()):
        parts = [
            '<?xml version="1.0" encoding="UTF-8"?>',
            '<VOTABLE version="1.4" xmlns="http://www.ivoa.net/xml/VOTable/v1.3">',
            '<RESOURCE>',
        ]
        for name, val, text in infos:
            parts.append(f'<INFO name="{name}" value="{val}">{text}</INFO>')
        if colnames:
            parts.append('<TABLE>')
            for col, dt, unit in zip(colnames, types, units):
                unit_attr = f' unit="{unit}"' if unit else ''
                arr = ' arraysize="*"' if dt == 'char' else ''
                parts.append(
                    f'<FIELD name="{col}" datatype="{dt}"{arr}{unit_attr}/>'
                )
            parts.append('<DATA><TABLEDATA>')
            for row in rows:
                tds = ''.join(f'<TD>{v}</TD>' for v in row)
                parts.append(f'<TR>{tds}</TR>')
            parts.append('</TABLEDATA></DATA></TABLE>')
        parts.append('</RESOURCE></VOTABLE>')
        return '\n'.join(parts).encode('utf-8')

    @staticmethod
    def _patch_http_get(monkeypatch, handler):
        import requests

        def wrapped(url, params=None, timeout=30.0):
            resp = handler(url, params or {})
            if not hasattr(resp, 'raise_for_status'):
                resp.raise_for_status = lambda: None
            return resp

        monkeypatch.setattr(requests, 'get', wrapped)

    def test_backend_classes_and_helpers(self, monkeypatch, caplog):
        from types import SimpleNamespace
        import requests
        from astropop.catalogs.backends import _base as bbase
        from astropop.catalogs.backends import (
            ConeSearchBackend, ESAGaiaTAPBackend, GAVOTAPBackend,
            IRSATAPBackend, TAPBackend, VizierBackend,
        )

        assert_equal(catalogs.GSC242Catalog.available_backends(), ('vizier', 'stsci'))
        assert_equal(catalogs.SkyMapperCatalog.available_backends(), ('vizier', 'skymapper'))
        assert_equal(catalogs.PS1Catalog.available_backends(), ('vizier', 'mast'))
        assert_equal(catalogs.GaiaSyntPhotCatalog.available_backends(), ('vizier', 'esa'))
        assert_equal(catalogs.UCAC4Catalog.available_backends(), ('vizier', 'gavo'))
        assert_equal(catalogs.UCAC5Catalog.available_backends(), ('vizier', 'gavo'))
        assert_equal(catalogs.SDSS16Catalog.available_backends(), ('vizier', 'skyserver'))
        assert_equal(catalogs.DENISCatalog.available_backends(), ('vizier',))
        assert_equal(repr(VizierBackend('ucac4')), "VizierBackend(name='vizier')")
        assert_equal(repr(ESAGaiaTAPBackend('public.tycho2')), "ESAGaiaTAPBackend(name='esa')")
        assert_equal(repr(GAVOTAPBackend('ucac4.main')), "GAVOTAPBackend(name='gavo')")
        assert_equal(repr(IRSATAPBackend('fp_psc')), "IRSATAPBackend(name='irsa')")
        assert_equal(repr(ConeSearchBackend('https://example.test')), "ConeSearchBackend(name='conesearch')")

        tap = TAPBackend('https://example.test/tap', 'tbl')
        adql = tap.build_query(SkyCoord(10.0, 20.0, unit='deg'), Angle('1 arcmin'), limit=5)
        assert_in('SELECT TOP 5 * FROM tbl WHERE', adql)

        with pytest.raises(ValueError, match='No alternative backend'):
            catalogs.DENISCatalog._resolve_backends('alternative')
        with pytest.raises(ValueError, match='No backends configured'):
            DummySourcesCatalog._resolve_backends('auto')

        # mask_sentinel, sort_by_separation, rename_columns, convert_deg_yr_to_mas_yr
        tbl = Table({'a': [1.0, -999.0] * u.mag})
        bbase.mask_sentinel(tbl, 'missing')
        bbase.mask_sentinel(tbl, 'a')
        assert_true(np.isnan(tbl['a'][1]))
        assert_equal(tbl['a'].unit, u.mag)

        bbase.rename_columns(tbl, {'A': 'b'}, case_insensitive=True)
        assert_in('b', tbl.colnames)

        empty_tbl = Table()
        bbase.mask_sentinel(empty_tbl, 'a')
        assert_is(
            bbase.sort_by_separation(empty_tbl, SkyCoord(0, 0, unit='deg'), 'a', 'b'),
            empty_tbl,
        )

        # _parse_votable_response: empty, overflow warning, error INFO
        assert_equal(len(bbase._parse_votable_response(self._make_votable_bytes([], [], [], []))), 0)

        overflow_xml = self._make_votable_bytes(
            ['x'], ['double'], ['deg'], [[1.0]],
            infos=[('QUERY_STATUS', 'OVERFLOW', '')],
        )
        with caplog.at_level('WARNING', logger='astropop'):
            otbl = bbase._parse_votable_response(overflow_xml)
        assert_equal(len(otbl), 1)
        assert_in('OVERFLOW', caplog.text)

        err_xml = self._make_votable_bytes(
            [], [], [], [], infos=[('QUERY_STATUS', 'ERROR', 'bad adql')]
        )
        with pytest.raises(RuntimeError, match='Archive query error'):
            bbase._parse_votable_response(err_xml)

        # _get_with_retry retries transient timeout once
        calls = {'n': 0}

        def fake_get(url, params=None, timeout=30.0):
            calls['n'] += 1
            if calls['n'] == 1:
                raise TimeoutError('slow')
            return SimpleNamespace(content=b'ok', raise_for_status=lambda: None)

        monkeypatch.setattr(requests, 'get', fake_get)
        monkeypatch.setattr('time.sleep', lambda *_: None)
        resp = bbase._get_with_retry('https://example.test', {'a': 1})
        assert_equal(resp.content, b'ok')
        assert_equal(calls['n'], 2)

        # VizierBackend.create_client timeout forwarding
        vb = VizierBackend('ucac4')
        client = vb.create_client(timeout=12)
        assert_equal(client.TIMEOUT, 12)

        # _OnlineSourcesCatalog._parse_table abstract default and SurveyCatalog no mag col
        base_cat = _OnlineSourcesCatalog.__new__(_OnlineSourcesCatalog)
        with pytest.raises(NotImplementedError):
            base_cat._parse_table(Table(), vb)
        vsx_inst = catalogs.VSXCatalog.__new__(catalogs.VSXCatalog)
        with pytest.raises(ValueError, match='no magnitude column'):
            vsx_inst._filter_magnitudes(Table(), 'V')

    def test_query_gsc242_stsci_mocked(self, monkeypatch):
        from types import SimpleNamespace

        xml = self._make_votable_bytes(
            ['hstID', 'ra', 'dec', 'rapm', 'decpm', 'epoch',
             'VMag', 'VMagErr', 'BMag', 'BMagErr'],
            ['char', 'double', 'double', 'float', 'float', 'float',
             'float', 'float', 'float', 'float'],
            ['', 'deg', 'deg', 'mas/yr', 'mas/yr', 'yr',
             'mag', 'mag', 'mag', 'mag'],
            [
                ['FAR', 2.75, -54.30, 1.0, 2.0, 2015.5, 13.0, 0.05, 13.5, 0.06],
                ['S17J000168', 2.7168, -54.2906, 6.1, 9.7, 2015.5, 10.626, 0.043, 11.2, 0.05],
            ],
        )
        empty_xml = self._make_votable_bytes([], [], [], [])
        responses = [xml, empty_xml]

        self._patch_http_get(
            monkeypatch, lambda url, params: SimpleNamespace(content=responses.pop(0))
        )
        cat = catalogs.gsc242((2.7167, -54.2906), '1 arcmin',
                              band=['V'], backend='stsci')
        assert_equal(cat.backend, 'stsci')
        assert_equal(cat.used_backend, 'stsci')
        assert_equal(list(cat.sources_id()), ['GSC2 S17J000168', 'GSC2 FAR'])
        assert_almost_equal(cat.mag_list('V')[0], [10.626, 0.043], decimal=3)
        assert_almost_equal(cat.skycoord().obstime.jyear, [2015.5, 2015.5])

        with pytest.raises(EmptyCatalogError, match='No sources found in'):
            catalogs.gsc242((2.7167, -54.2906), '1 arcmin',
                            band=['V'], backend='alternative')

    def test_query_skymapper_tap_mocked(self, monkeypatch):
        from types import SimpleNamespace

        xml = self._make_votable_bytes(
            ['object_id', 'smss_j', 'raj2000', 'dej2000', 'mean_epoch',
             'flags', 'class_star', 'g_psf', 'e_g_psf'],
            ['long', 'char', 'double', 'double', 'double',
             'short', 'float', 'float', 'float'],
            ['', '', 'deg', 'deg', 'd', '', '', 'mag', 'mag'],
            [
                [999, 'FAR', 2.75, -54.30, 58000.0, 0, 0.9, 14.0, 0.02],
                [503264202, '001051.99-541726.1', 2.7168, -54.2906,
                 57880.3866, 0, 0.95, 10.5768, 0.011],
            ],
        )
        empty_xml = self._make_votable_bytes([], [], [], [])
        responses = [xml, empty_xml]
        captured_queries = []

        def fake_get(url, params):
            captured_queries.append(params['QUERY'])
            return SimpleNamespace(content=responses.pop(0))

        self._patch_http_get(monkeypatch, fake_get)
        cat = catalogs.skymapper((2.7167, -54.2906), '1 arcmin',
                                 band=['g'], backend='skymapper')
        assert_equal(cat.used_backend, 'skymapper')
        assert_in('g_psf, e_g_psf', captured_queries[0])
        assert_equal(cat.sources_id()[0], 'SMSS-DR4 503264202')
        assert_almost_equal(cat.mag_list('g')[0], [10.5768, 0.011], decimal=4)
        assert_almost_equal(cat.skycoord().obstime.mjd[0], 57880.3866)

        with pytest.raises(EmptyCatalogError, match='No sources found in'):
            catalogs.skymapper((2.7167, -54.2906), '1 arcmin',
                               band=['g'], backend='alternative')

    def test_query_ps1_mast_pagination_and_sentinels(self, monkeypatch):
        from types import SimpleNamespace

        page1 = (
            'objID,raMean,decMean,epochMean,qualityFlag,nDetections,gMeanPSFMag,gMeanPSFMagErr\n'
            '200,101.30,-16.72,56000.0,16,5,15.0,0.02\n'
            '100,101.287,-16.716,-999.0,16,5,-999.0,-999.0\n'
        )
        page2 = (
            'objID,raMean,decMean,epochMean,qualityFlag,nDetections,gMeanPSFMag,gMeanPSFMagErr\n'
            '300,101.29,-16.718,56100.5,16,5,13.5,0.01\n'
        )
        empty_pages = ['', 'objID,raMean,decMean,epochMean,qualityFlag,nDetections,gMeanPSFMag,gMeanPSFMagErr\n']
        pages = [page1, page2, empty_pages[0], empty_pages[1]]

        monkeypatch.setattr(catalogs.MASTPS1Backend, 'PAGESIZE', 2)
        self._patch_http_get(
            monkeypatch, lambda url, params: SimpleNamespace(text=pages.pop(0))
        )
        cat = catalogs.ps1((101.28715, -16.7161158), '1 arcmin',
                           band=['g'], backend='mast')
        assert_equal(cat.used_backend, 'mast')
        assert_equal(list(cat.sources_id()), ['PS1 100', 'PS1 300', 'PS1 200'])
        assert_true(np.isnan(cat.magnitude('g').nominal[0]))
        assert_true(np.isnan(cat.magnitude('g').std_dev[0]))
        assert_almost_equal(cat.mag_list('g')[1], [13.5, 0.01], decimal=3)
        assert_true(bool(cat.skycoord().obstime.mask[0]))

        for _ in range(2):
            with pytest.raises(EmptyCatalogError, match='No sources found in'):
                catalogs.ps1((101.28715, -16.7161158), '1 arcmin',
                             band=['g'], backend='alternative')

    def test_query_gaia_syntphot_esa_mocked(self, monkeypatch):
        from types import SimpleNamespace

        xml = self._make_votable_bytes(
            ['source_id', 'ra', 'dec', 'c_star', 'v_jkc_mag', 'y_ps1_mag'],
            ['long', 'double', 'double', 'float', 'float', 'float'],
            ['', 'deg', 'deg', '', 'mag', 'mag'],
            [
                [111, 2.75, -54.30, 0.0, 14.0, 13.8],
                [4923784391133336960, 2.7168, -54.2906, -0.0028, 10.5963, 10.123],
            ],
        )
        empty_xml = self._make_votable_bytes([], [], [], [])
        responses = [xml, empty_xml]

        self._patch_http_get(
            monkeypatch, lambda url, params: SimpleNamespace(content=responses.pop(0))
        )
        cat = catalogs.gaia_syntphot((2.7167, -54.2906), '1 arcmin',
                                     band=['V', 'y'], backend='esa')
        assert_equal(cat.used_backend, 'esa')
        assert_equal(cat.sources_id()[0], 'Gaia DR3 4923784391133336960')
        assert_almost_equal(cat.magnitude('V').nominal[0], 10.5963, decimal=4)
        assert_almost_equal(cat.magnitude('y').nominal[0], 10.123, decimal=4)
        assert_almost_equal(cat.skycoord().obstime.jyear, 2016.0)

        with pytest.raises(EmptyCatalogError, match='No sources found in'):
            catalogs.gaia_syntphot((2.7167, -54.2906), '1 arcmin',
                                   band=['V'], backend='alternative')

    def test_vizier_backend_selection_and_auto_fallback(self, monkeypatch, caplog):
        from types import SimpleNamespace
        from astroquery.utils import TableList
        from astropop.catalogs.backends import vizier as vizier_backend

        with pytest.raises(ValueError, match='Unknown backend'):
            catalogs.ps1((101.287, -16.716), '1 arcmin', backend='bad')
        with pytest.raises(ValueError, match='No alternative backend'):
            catalogs.denis((20.0, -2.0), '1 arcmin', backend='alternative')

        ps1_csv = (
            'objID,raMean,decMean,epochMean,qualityFlag,nDetections,gMeanPSFMag,gMeanPSFMagErr\n'
            '1,101.287,-16.716,56000.0,16,5,14.2,0.02\n'
        )
        self._patch_http_get(
            monkeypatch, lambda url, params: SimpleNamespace(text=ps1_csv)
        )

        class DummyVizier:
            def __init__(self, **kwargs):
                self.ROW_LIMIT = 50

        monkeypatch.setattr(vizier_backend, 'Vizier', DummyVizier)

        # 1. VizieR raises transient error -> auto falls back cleanly to MAST
        monkeypatch.setattr(
            vizier_backend, '_vizier_query_region',
            lambda *a, **kw: (_ for _ in ()).throw(TimeoutError('vizier down')),
        )
        with caplog.at_level('WARNING', logger='astropop'):
            cat_err = catalogs.ps1((101.287, -16.716), '1 arcmin', band=['g'])
        assert_equal(cat_err.sources_id(), ['PS1 1'])
        assert_equal(cat_err.used_backend, 'mast')
        assert_in('falling back', caplog.text)

        # 2. backend='vizier' disables fallback and raises original error
        with pytest.raises(TimeoutError, match='vizier down'):
            catalogs.ps1((101.287, -16.716), '1 arcmin', band=['g'],
                         backend='vizier')

        # 3. Single-backend catalog with backend='auto' raises original error
        with pytest.raises(TimeoutError, match='vizier down'):
            catalogs.denis((20.0, -2.0), '1 arcmin', band=['I'], backend='auto')

        # 4. VizieR returns empty TableList -> auto falls back; vizier raises EmptyCatalogError
        monkeypatch.setattr(vizier_backend, '_vizier_query_region', lambda *a, **kw: TableList([]))
        caplog.clear()
        with caplog.at_level('WARNING', logger='astropop'):
            cat_empty = catalogs.ps1((101.287, -16.716), '1 arcmin', band=['g'])
        assert_equal(cat_empty.sources_id(), ['PS1 1'])
        assert_in('returned no rows', caplog.text)

        with pytest.raises(EmptyCatalogError, match='No sources found in'):
            catalogs.ps1((101.287, -16.716), '1 arcmin', band=['g'],
                         backend='vizier')

    def test_gaia_dr3_esa_and_backend_fallback(self, monkeypatch, caplog):
        from types import SimpleNamespace
        from astropop.catalogs import gaia
        from astropop.catalogs.backends import vizier as vizier_backend

        captured_queries = []
        xml = self._make_votable_bytes(
            [
                'source_id', 'designation', 'ra', 'dec', 'pmra', 'pmdec',
                'parallax', 'parallax_error', 'radial_velocity',
                'radial_velocity_error', 'phot_variable_flag',
                'non_single_star', 'in_galaxy_candidates',
                'in_qso_candidates', 'duplicated_source',
                'phot_g_mean_mag', 'phot_g_mean_flux_over_error',
            ],
            [
                'long', 'char', 'double', 'double', 'double', 'double',
                'double', 'float', 'float', 'float', 'char',
                'short', 'boolean', 'boolean', 'boolean', 'float', 'float',
            ],
            [
                '', '', 'deg', 'deg', 'mas / yr', 'mas / yr',
                'mas', 'mas', 'km / s', 'km / s', '',
                '', '', '', '', 'mag', '',
            ],
            [
                [10, 'Gaia DR3 10', 2.75, -54.30, 1.0, 2.0, 0.5, 0.05,
                 12.0, 1.0, 'CONSTANT', 0, False, False, False, 14.0, -1.0],
                [20, 'Gaia DR3 20', 2.7167, -54.2906, 3.0, -4.0, 1.2, 0.04,
                 -5.0, 0.5, 'VARIABLE', 1, False, True, False, 11.5, 100.0],
            ],
        )
        empty_xml = self._make_votable_bytes([], [], [], [])
        responses = [xml, empty_xml, xml]

        def fake_get(url, params):
            captured_queries.append(params['QUERY'])
            return SimpleNamespace(content=responses.pop(0))

        self._patch_http_get(monkeypatch, fake_get)
        cat = gaia.gaiadr3((2.7167, -54.2906), '1 arcmin', band=['G'],
                           max_g_mag=15.0, backend='esa')
        assert_equal(cat.used_backend, 'esa')
        assert_equal(cat.max_g_mag, 15.0)
        assert_equal(cat.reference_epoch, 2016.0)
        assert_in('phot_g_mean_mag < 15.0', captured_queries[0])
        assert_equal(list(cat.source_id()), [20, 10])
        assert_almost_equal(cat.mag_list('G')[0][1], (2.5 / np.log(10.0)) / 100.0,
                            decimal=5)
        assert_true(np.isnan(cat.magnitude('G').std_dev[1]))

        with pytest.raises(EmptyCatalogError, match='No sources found in'):
            gaia.gaiadr3((2.7167, -54.2906), '1 arcmin', band=['G'],
                         backend='alternative')

        with pytest.raises(TypeError, match='max_g_mag'):
            gaia.gaiadr3((2.7167, -54.2906), '1 arcmin', max_g_mag=True)

        class DummyVizier:
            def __init__(self, **kwargs):
                self.ROW_LIMIT = 50

        monkeypatch.setattr(vizier_backend, 'Vizier', DummyVizier)
        monkeypatch.setattr(
            vizier_backend, '_vizier_query_region',
            lambda *a, **kw: (_ for _ in ()).throw(TimeoutError('vizier down')),
        )
        with caplog.at_level('WARNING', logger='astropop'):
            cat_fb = gaia.gaiadr3((2.7167, -54.2906), '1 arcmin', band=['G'])
        assert_equal(cat_fb.used_backend, 'esa')
        assert_equal(list(cat_fb.source_id()), [20, 10])
        assert_in('falling back', caplog.text)

        with pytest.raises(TimeoutError, match='vizier down'):
            gaia.gaiadr3((2.7167, -54.2906), '1 arcmin', band=['G'],
                         backend='vizier')

    def test_query_apass9_tycho2_hip_esa_mocked(self, monkeypatch):
        from types import SimpleNamespace

        apass_xml = self._make_votable_bytes(
            ['raj2000', 'dej2000', 'vmag', 'e_vmag', 'g_mag', 'e_g_mag'],
            ['double', 'double', 'float', 'float', 'float', 'float'],
            ['deg', 'deg', 'mag', 'mag', 'mag', 'mag'],
            [[2.7167, -54.2906, 11.2, 0.03, 11.6, 0.04]],
        )
        tycho_xml = self._make_votable_bytes(
            ['tyc1', 'tyc2', 'tyc3', 'ra', 'dec', 'ra_mdeg', 'de_mdeg',
             'pm_ra', 'pm_de', 'bt_mag', 'e_bt_mag', 'vt_mag', 'e_vt_mag'],
            ['char', 'char', 'char', 'double', 'double', 'double', 'double',
             'float', 'float', 'float', 'float', 'float', 'float'],
            ['', '', '', 'deg', 'deg', 'deg', 'deg',
             'mas / yr', 'mas / yr', 'mag', 'mag', 'mag', 'mag'],
            [
                ['8463', '2', '1', 2.75, -54.30, '', '', 0.0, 0.0, 10.5, 0.03, 10.1, 0.02],
                ['8463', '1', '1', 2.7167, -54.2906, 2.7168, -54.2906, 5.0, -3.0, 9.5, 0.02, 9.1, 0.01],
            ],
        )
        hip_xml = self._make_votable_bytes(
            ['hip', 'ra_rad', 'de_rad', 'pm_ra', 'pm_de',
             'plx', 'e_plx', 'sn', 'f2', 'hp_mag', 'e_hp_mag'],
            ['int', 'double', 'double', 'float', 'float',
             'float', 'float', 'short', 'float', 'float', 'float'],
            ['', 'rad', 'rad', 'mas / yr', 'mas / yr',
             'mas', 'mas', '', '', 'mag', 'mag'],
            [
                [999, np.deg2rad(101.5), np.deg2rad(-16.9), 0.0, 0.0,
                 5.0, 0.5, 5, 0.1, 6.0, 0.01],
                [32349, np.deg2rad(101.287), np.deg2rad(-16.716), -546.0, -1223.0,
                 379.2, 1.6, 5, 0.0, -1.09, 0.002],
            ],
        )
        empty_xml = self._make_votable_bytes([], [], [], [])
        responses = [apass_xml, empty_xml, tycho_xml, empty_xml, hip_xml, empty_xml]

        self._patch_http_get(
            monkeypatch, lambda url, params: SimpleNamespace(content=responses.pop(0))
        )

        ap = catalogs.apass9((2.7167, -54.2906), '1 arcmin',
                             band=['V', 'g_'], backend='esa')
        assert_almost_equal(ap.magnitude('V').nominal[0], 11.2, decimal=3)
        assert_almost_equal(ap.magnitude('g_').nominal[0], 11.6, decimal=3)
        with pytest.raises(EmptyCatalogError, match='No sources found in'):
            catalogs.apass9((2.7167, -54.2906), '1 arcmin', band=['V'], backend='alternative')

        tyc = catalogs.tycho2((2.7167, -54.2906), '1 arcmin',
                              band=['BT', 'VT'], backend='esa')
        assert_equal(list(tyc.sources_id()), ['TYC 8463-1-1', 'TYC 8463-2-1'])
        assert_almost_equal(tyc.skycoord().ra.deg[1], 2.75, decimal=4)
        with pytest.raises(EmptyCatalogError, match='No sources found in'):
            catalogs.tycho2((2.7167, -54.2906), '1 arcmin', band=['VT'], backend='alternative')

        hp = catalogs.hip((101.287, -16.716), '1 deg',
                          band=['Hp'], backend='esa')
        assert_equal(list(hp.sources_id()), ['HIP 32349', 'HIP 999'])
        assert_almost_equal(hp.magnitude('Hp').nominal[0], -1.09, decimal=2)
        with pytest.raises(EmptyCatalogError, match='No sources found in'):
            catalogs.hip((101.287, -16.716), '1 deg', band=['Hp'], backend='alternative')

    def test_query_twomass_wise_allwise_irsa_mocked(self, monkeypatch):
        from types import SimpleNamespace

        tm_xml = self._make_votable_bytes(
            ['designation', 'ra', 'dec', 'jdate',
             'j_m', 'j_msigcom', 'h_m', 'h_msigcom', 'k_m', 'k_msigcom'],
            ['char', 'double', 'double', 'double',
             'float', 'float', 'float', 'float', 'float', 'float'],
            ['', 'deg', 'deg', 'd', 'mag', 'mag', 'mag', 'mag', 'mag', 'mag'],
            [['001052-541726', 2.7167, -54.2906, 2451545.0,
              10.1, 0.02, 9.8, 0.02, 9.6, 0.03]],
        )
        wise_xml = self._make_votable_bytes(
            ['designation', 'ra', 'dec', 'w1mpro', 'w1sigmpro',
             'j_m_2mass', 'j_msig_2mass'],
            ['char', 'double', 'double', 'float', 'float', 'float', 'float'],
            ['', 'deg', 'deg', 'mag', 'mag', 'mag', 'mag'],
            [['J001052.00-541726.3', 2.7167, -54.2906, 9.5, 0.02, 10.1, 0.02]],
        )
        allwise_xml = self._make_votable_bytes(
            ['designation', 'ra', 'dec', 'pmra', 'pmdec',
             'w1mpro', 'w1sigmpro'],
            ['char', 'double', 'double', 'float', 'float', 'float', 'float'],
            ['', 'deg', 'deg', 'mas / yr', 'mas / yr', 'mag', 'mag'],
            [['J001052.00-541726.3', 2.7167, -54.2906, 10.0, -5.0, 9.4, 0.02]],
        )
        empty_xml = self._make_votable_bytes([], [], [], [])
        responses = [tm_xml, empty_xml, wise_xml, empty_xml, allwise_xml, empty_xml]

        self._patch_http_get(
            monkeypatch, lambda url, params: SimpleNamespace(content=responses.pop(0))
        )

        tm = catalogs.twomass((2.7167, -54.2906), '1 arcmin',
                              band=['J', 'H', 'K'], backend='irsa')
        assert_equal(tm.sources_id()[0], '2MASS 001052-541726')
        assert_almost_equal(tm.magnitude('K').nominal[0], 9.6, decimal=2)
        with pytest.raises(EmptyCatalogError, match='No sources found in'):
            catalogs.twomass((2.7167, -54.2906), '1 arcmin', band=['J'], backend='alternative')

        wi = catalogs.wise((2.7167, -54.2906), '1 arcmin',
                           band=['W1', 'J'], backend='irsa')
        assert_equal(wi.sources_id(), ['WISE J001052.00-541726.3'])
        assert_almost_equal(wi.magnitude('W1').nominal[0], 9.5, decimal=2)
        with pytest.raises(EmptyCatalogError, match='No sources found in'):
            catalogs.wise((2.7167, -54.2906), '1 arcmin', band=['W1'], backend='alternative')

        aw = catalogs.allwise((2.7167, -54.2906), '1 arcmin',
                              band=['W1'], backend='irsa')
        assert_equal(aw.sources_id(), ['AllWISE J001052.00-541726.3'])
        assert_almost_equal(aw.skycoord().pm_ra_cosdec.value[0], 10.0, decimal=1)
        with pytest.raises(EmptyCatalogError, match='No sources found in'):
            catalogs.allwise((2.7167, -54.2906), '1 arcmin', band=['W1'], backend='alternative')

    def test_extra_columns_normalization_and_queries(self, monkeypatch):
        from types import SimpleNamespace
        from astropop.catalogs import _online_tools as ot
        from astropop.catalogs import gaia, simbad as simbad_mod
        from astropop.catalogs.backends import vizier as vizier_backend

        assert_equal(ot._normalize_extra_columns(None), [])
        assert_equal(ot._normalize_extra_columns('ruwe'), ['ruwe'])
        assert_equal(
            ot._normalize_extra_columns(['ruwe', 'phot_g_n_obs', 'ruwe']),
            ['ruwe', 'phot_g_n_obs'],
        )
        for bad in (b'ruwe', '', ['valid', ''], [123]):
            with pytest.raises(ValueError, match='extra_columns'):
                ot._normalize_extra_columns(bad)

        # VizieR path extra_columns
        captured_viz = []

        class RecordingVizier:
            ROW_LIMIT = -1

            def __init__(self, **kwargs):
                captured_viz.append(kwargs.get('columns'))

        monkeypatch.setattr(vizier_backend, 'Vizier', RecordingVizier)
        monkeypatch.setattr(
            vizier_backend, '_vizier_query_region',
            lambda *a, **kw: [Table({
                'objID': [1],
                'RAJ2000': [101.287] * u.deg,
                'DEJ2000': [-16.716] * u.deg,
                'Epoch': [56000.0] * u.d,
                'gmag': [14.2] * u.mag,
                'e_gmag': [0.02] * u.mag,
                'gMeanKronMag': [14.1] * u.mag,
            })],
        )
        vcat = catalogs.ps1((101.287, -16.716), '1 arcmin', band=['g'],
                            backend='vizier', extra_columns='gMeanKronMag')
        assert_in('gMeanKronMag', captured_viz[0])
        assert_equal(vcat.extra_columns, ['gMeanKronMag'])
        assert_in('gMeanKronMag', vcat.query_table.colnames)

        # Alternative backends: PS1, GSC242, gaia_syntphot JOIN, tycho2, gaiadr3
        ps1_csv = (
            'objID,raMean,decMean,epochMean,qualityFlag,nDetections,'
            'gMeanPSFMag,gMeanPSFMagErr,gMeanKronMag\n'
            '1,101.287,-16.716,56000.0,16,5,14.2,0.02,14.1\n'
        )
        gsc_xml = self._make_votable_bytes(
            ['hstID', 'ra', 'dec', 'rapm', 'decpm', 'epoch',
             'gaiaGMag', 'gaiaGMagErr', 'class'],
            ['char', 'double', 'double', 'float', 'float', 'float',
             'float', 'float', 'short'],
            ['', 'deg', 'deg', 'mas / yr', 'mas / yr', 'yr', 'mag', 'mag', ''],
            [['S1', 2.7167, -54.2906, 1.0, -2.0, 2015.5, 12.0, 0.01, 0]],
        )
        synt_xml = self._make_votable_bytes(
            ['source_id', 'ra', 'dec', 'c_star', 'v_jkc_mag', 'r_jkc_mag', 'parallax'],
            ['long', 'double', 'double', 'float', 'float', 'float', 'double'],
            ['', 'deg', 'deg', '', 'mag', 'mag', 'mas'],
            [[4923784391133336960, 2.7167, -54.2906, 0.0, 10.5, 10.2, 5.1]],
        )
        tyc_xml = self._make_votable_bytes(
            ['tyc1', 'tyc2', 'tyc3', 'ra', 'dec', 'ra_mdeg', 'de_mdeg',
             'pm_ra', 'pm_de', 'vt_mag', 'e_vt_mag'],
            ['char', 'char', 'char', 'double', 'double', 'double', 'double',
             'float', 'float', 'float', 'float'],
            ['', '', '', 'deg', 'deg', 'deg', 'deg',
             'mas / yr', 'mas / yr', 'mag', 'mag'],
            [['8463', '1', '1', 2.7167, -54.2906, 2.7168, -54.2906,
              5.0, -3.0, 9.1, 0.01]],
        )
        gaia_xml = self._make_votable_bytes(
            [
                'source_id', 'designation', 'ra', 'dec', 'pmra', 'pmdec',
                'parallax', 'parallax_error', 'radial_velocity',
                'radial_velocity_error', 'phot_variable_flag',
                'non_single_star', 'in_galaxy_candidates',
                'in_qso_candidates', 'duplicated_source',
                'phot_g_mean_mag', 'phot_g_mean_flux_over_error', 'ruwe',
            ],
            [
                'long', 'char', 'double', 'double', 'double', 'double',
                'double', 'float', 'float', 'float', 'char',
                'short', 'boolean', 'boolean', 'boolean', 'float', 'float', 'float',
            ],
            [
                '', '', 'deg', 'deg', 'mas / yr', 'mas / yr',
                'mas', 'mas', 'km / s', 'km / s', '',
                '', '', '', '', 'mag', '', '',
            ],
            [[20, 'Gaia DR3 20', 2.7167, -54.2906, 3.0, -4.0, 1.2, 0.04,
              -5.0, 0.5, 'CONSTANT', 0, False, False, False, 11.5, 100.0, 1.03]],
        )
        recorded_sql = []

        def fake_get(url, params):
            if 'QUERY' in params:
                recorded_sql.append(params['QUERY'])
            if 'columns' in params:
                assert_in('gMeanKronMag', params['columns'])
                return SimpleNamespace(text=ps1_csv)
            if params.get('CAT') == 'GSC242':
                return SimpleNamespace(content=gsc_xml)
            if 'synthetic_photometry_gspc' in params.get('QUERY', ''):
                return SimpleNamespace(content=synt_xml)
            if 'public.tycho2' in params.get('QUERY', ''):
                return SimpleNamespace(content=tyc_xml)
            return SimpleNamespace(content=gaia_xml)

        self._patch_http_get(monkeypatch, fake_get)

        ps1_alt = catalogs.ps1((101.287, -16.716), '1 arcmin', band=['g'],
                               backend='alternative', extra_columns='gMeanKronMag')
        assert_in('gMeanKronMag', ps1_alt.query_table.colnames)

        gsc_alt = catalogs.gsc242((2.7167, -54.2906), '1 arcmin', band=['G'],
                                  backend='alternative', extra_columns=['class'])
        assert_in('class', gsc_alt.query_table.colnames)

        synt_alt = catalogs.gaia_syntphot(
            (2.7167, -54.2906), '1 arcmin', band=['V'], backend='alternative',
            extra_columns=['ra', 'r_jkc_mag', 'g.parallax'],
        )
        assert_in('s.r_jkc_mag', recorded_sql[-1])
        assert_in('g.parallax', recorded_sql[-1])
        assert_in('r_jkc_mag', synt_alt.query_table.colnames)

        tyc_alt = catalogs.tycho2((2.7167, -54.2906), '1 arcmin', band=['VT'],
                                  backend='alternative', extra_columns=['ra'])
        assert_in('ra', tyc_alt.query_table.colnames)
        assert_not_in('dec', tyc_alt.query_table.colnames)

        gaia_alt = gaia.gaiadr3((2.7167, -54.2906), '1 arcmin', band=['G'],
                                backend='alternative', extra_columns=['ruwe'])
        assert_equal(gaia_alt.extra_columns, ['ruwe'])
        assert_in('ruwe', recorded_sql[-1])
        assert_in('ruwe', gaia_alt.query_table.colnames)

        # GaiaDR3 VizieR requested columns with extra_columns
        captured_gaia = []

        class RecordingGaiaVizier:
            ROW_LIMIT = -1

            def __init__(self, **kwargs):
                captured_gaia.append(kwargs.get('columns'))

        monkeypatch.setattr(vizier_backend, 'Vizier', RecordingGaiaVizier)
        monkeypatch.setattr(
            vizier_backend, '_vizier_query_region',
            lambda *a, **kw: [Table({
                'Source': np.array([20], dtype=np.int64),
                'DR3Name': ['Gaia DR3 20'],
                'RA_ICRS': [2.7167] * u.deg,
                'DE_ICRS': [-54.2906] * u.deg,
                'pmRA': [1.0] * (u.mas / u.yr),
                'pmDE': [1.0] * (u.mas / u.yr),
                'Plx': [1.0] * u.mas,
                'e_Plx': [0.1] * u.mas,
                'RV': [0.0] * (u.km / u.s),
                'e_RV': [1.0] * (u.km / u.s),
                'VarFlag': ['CONSTANT'],
                'NSS': [0],
                'Gal': [0],
                'QSO': [0],
                'Dup': [0],
                'Gmag': [11.5] * u.mag,
                'e_Gmag': [0.01] * u.mag,
                'RUWE': [1.01],
            })],
        )
        gaia_viz = gaia.gaiadr3((2.7167, -54.2906), '1 arcmin', band=['G'],
                                backend='vizier', extra_columns='RUWE')
        assert_in('RUWE', captured_gaia[0])
        assert_in('RUWE', gaia_viz.query_table.colnames)

        # SIMBAD extra_columns forwarded to add_votable_fields and retained
        added_fields = []

        class FakeSimbad:
            ROW_LIMIT = -1

            def __init__(self, **kwargs):
                pass

            def add_votable_fields(self, *fields):
                added_fields.extend(fields)

            def query_region(self, center, radius):
                return Table({
                    'main_id': ['* alf CMa'],
                    'ra': [101.287] * u.deg,
                    'dec': [-16.716] * u.deg,
                    'pmra': [0.0] * (u.mas / u.yr),
                    'pmdec': [0.0] * (u.mas / u.yr),
                    'coo_bibcode': ['bib'],
                    'otype': ['Star'],
                })

            def list_votable_fields(self):
                return Table({'name': ['main_id', 'ra', 'dec', 'otype']})

        monkeypatch.setattr(simbad_mod, 'Simbad', FakeSimbad)
        sim_cat = simbad_mod.SimbadCatalog(
            (101.287, -16.716), '10 arcsec', extra_columns='otype'
        )
        assert_in('otype', added_fields)
        assert_equal(sim_cat.extra_columns, ['otype'])
        assert_in('otype', sim_cat.query_table.colnames)
        assert_in('otype', sim_cat.available_columns())
        assert_in('otype', simbad_mod.SimbadCatalog.available_columns())

        # Direct SimbadBackend query_region without pre-built client
        sb = simbad_mod.SimbadBackend()
        raw_sb = sb.query_region(
            SkyCoord(101.287, -16.716, unit='deg'), Angle('10 arcsec'),
            columns=['otype'],
        )
        assert_equal(len(raw_sb), 1)

    def test_available_columns_vizier_alternative_and_fallback(self, monkeypatch, caplog):
        from types import SimpleNamespace
        from astropop.catalogs import _online_tools as ot
        from astropop.catalogs import gaia

        with pytest.raises(ValueError, match='No backends configured'):
            SurveyCatalog.available_columns()
        with pytest.raises(ValueError, match='No alternative backend'):
            catalogs.denis.available_columns(backend='alternative')

        schema_xml = (
            b'<?xml version="1.0"?>'
            b'<VOTABLE version="1.3" xmlns="http://www.ivoa.net/xml/VOTable/v1.3">'
            b'<RESOURCE><TABLE>'
            b'<FIELD name="RAJ2000" datatype="double" unit="deg"/>'
            b'<FIELD name="DEJ2000" datatype="double" unit="deg"/>'
            b'<FIELD name="Vmag" datatype="float" unit="mag"/>'
            b'</TABLE></RESOURCE></VOTABLE>'
        )
        err_xml = (
            b'<?xml version="1.0"?>'
            b'<VOTABLE version="1.3" xmlns="http://www.ivoa.net/xml/VOTable/v1.3">'
            b'<INFO name="Error" value="busy"/>'
            b'</VOTABLE>'
        )
        empty_xml = (
            b'<?xml version="1.0"?>'
            b'<VOTABLE version="1.3" xmlns="http://www.ivoa.net/xml/VOTable/v1.3">'
            b'<RESOURCE/>'
            b'</VOTABLE>'
        )

        schema_mode = {'value': 'failover'}

        class SchemaVizier:
            VIZIER_SERVER = 'vizier.cds.unistra.fr'
            ROW_LIMIT = -1

            def __init__(self, **kwargs):
                self.columns = kwargs.get('columns')

            def query_region_async(self, center, radius):
                mode = schema_mode['value']
                if mode == 'failover':
                    if self.VIZIER_SERVER == 'vizier.cds.unistra.fr':
                        return SimpleNamespace(content=err_xml, raise_for_status=lambda: None)
                    return SimpleNamespace(content=schema_xml, raise_for_status=lambda: None)
                if mode == 'non_xml':
                    return SimpleNamespace(content=b'not xml', raise_for_status=lambda: None)
                if mode == 'empty':
                    return SimpleNamespace(content=empty_xml, raise_for_status=lambda: None)
                raise TimeoutError('vizier offline')

        monkeypatch.setattr(ot, 'Vizier', SchemaVizier)
        cols = ot._vizier_available_columns('II/349/ps1')
        assert_equal(cols, ['RAJ2000', 'DEJ2000', 'Vmag'])
        assert_equal(
            catalogs.denis.available_columns(backend='auto'),
            ['RAJ2000', 'DEJ2000', 'Vmag'],
        )

        schema_mode['value'] = 'non_xml'
        assert_equal(ot._vizier_available_columns('II/349/ps1'), [])
        schema_mode['value'] = 'empty'
        assert_equal(ot._vizier_available_columns('II/349/ps1'), [])

        tap_cols_xml = self._make_votable_bytes(
            ['column_name'], ['char'], [''], [['source_id'], ['c_star']],
        )
        gsc_schema_xml = (
            b'<?xml version="1.0"?>'
            b'<VOTABLE version="1.3" xmlns="http://www.ivoa.net/xml/VOTable/v1.3">'
            b'<RESOURCE><TABLE>'
            b'<FIELD name="hstID" datatype="char"/>'
            b'<FIELD name="ra" datatype="double" unit="deg"/>'
            b'</TABLE></RESOURCE></VOTABLE>'
        )

        def fake_alt_get(url, params):
            if 'metadata.json' in url:
                return SimpleNamespace(
                    json=lambda: [{'name': 'objID'}, {'name': 'gMeanKronMag'}]
                )
            if params.get('CAT') == 'GSC242':
                return SimpleNamespace(content=gsc_schema_xml)
            return SimpleNamespace(content=tap_cols_xml)

        self._patch_http_get(monkeypatch, fake_alt_get)
        assert_equal(
            catalogs.ps1.available_columns(backend='mast'),
            ['objID', 'gMeanKronMag'],
        )
        assert_equal(
            catalogs.gsc242.available_columns(backend='stsci'),
            ['hstID', 'ra'],
        )
        assert_equal(
            catalogs.gaia_syntphot.available_columns(backend='esa'),
            ['ra', 'dec', 'source_id', 'c_star'],
        )
        assert_equal(
            gaia.gaiadr3.available_columns(backend='esa'),
            ['source_id', 'c_star'],
        )

        with caplog.at_level('WARNING', logger='astropop'):
            assert_equal(
                catalogs.ps1.available_columns(backend='auto'),
                ['objID', 'gMeanKronMag'],
            )
        assert_in('no schema columns', caplog.text)
        with pytest.raises(RuntimeError, match='Could not retrieve available columns'):
            catalogs.ps1.available_columns(backend='vizier')

        schema_mode['value'] = 'timeout'
        caplog.clear()
        with caplog.at_level('WARNING', logger='astropop'):
            assert_equal(
                gaia.gaiadr3.available_columns(backend='auto'),
                ['source_id', 'c_star'],
            )
        assert_in('Schema lookup on backend', caplog.text)
        with pytest.raises(TimeoutError, match='TimeOut obtained'):
            gaia.gaiadr3.available_columns(backend='vizier')

        # Instance calls on SurveyCatalog and GaiaDR3Catalog
        ps1_csv = (
            'objID,raMean,decMean,epochMean,qualityFlag,nDetections\n'
            '1,101.287,-16.716,56000.0,16,5\n'
        )
        self._patch_http_get(
            monkeypatch,
            lambda url, params: (
                SimpleNamespace(json=lambda: [{'name': 'objID'}, {'name': 'raMean'}])
                if 'metadata.json' in url
                else SimpleNamespace(text=ps1_csv)
            ),
        )
        ps1_inst = catalogs.ps1((101.287, -16.716), '1 arcmin',
                                band=None, backend='mast')
        assert_equal(ps1_inst.available_columns(), ['objID', 'raMean'])

        gaia_xml = self._make_votable_bytes(
            [
                'source_id', 'designation', 'ra', 'dec', 'pmra', 'pmdec',
                'parallax', 'parallax_error', 'radial_velocity',
                'radial_velocity_error', 'phot_variable_flag',
                'non_single_star', 'in_galaxy_candidates',
                'in_qso_candidates', 'duplicated_source',
            ],
            [
                'long', 'char', 'double', 'double', 'double', 'double',
                'double', 'float', 'float', 'float', 'char',
                'short', 'boolean', 'boolean', 'boolean',
            ],
            [
                '', '', 'deg', 'deg', 'mas / yr', 'mas / yr',
                'mas', 'mas', 'km / s', 'km / s', '',
                '', '', '', '',
            ],
            [[20, 'Gaia DR3 20', 2.7167, -54.2906, 3.0, -4.0, 1.2, 0.04,
              -5.0, 0.5, 'CONSTANT', 0, False, False, False]],
        )
        self._patch_http_get(
            monkeypatch,
            lambda url, params: (
                SimpleNamespace(content=tap_cols_xml)
                if 'tap_schema' in params.get('QUERY', '')
                else SimpleNamespace(content=gaia_xml)
            ),
        )
        gaia_inst = gaia.gaiadr3((2.7167, -54.2906), '1 arcmin',
                                 band=None, backend='esa')
        assert_equal(gaia_inst.available_columns(), ['source_id', 'c_star'])

    def test_require_query_raises_when_unpopulated(self):
        cat = DummySourcesCatalog((10.0, 20.0), '1 arcmin')
        cat._query = None
        with pytest.raises(RuntimeError, match='not been populated'):
            cat._require_query()

    def test_sesame_xml_security_and_parse_errors(self):
        from xml.etree.ElementTree import ParseError
        from astropop.catalogs.sesame import _parse_sesame_coords

        with pytest.raises(ParseError):
            _parse_sesame_coords(b'<Sesame><unclosed>')

        xxe_xml = (
            b'<?xml version="1.0"?>'
            b'<!DOCTYPE foo [<!ENTITY xxe "test">]>'
            b'<Sesame><Target><Resolver>'
            b'<jradeg>10.0</jradeg><jdedeg>20.0</jdedeg>'
            b'</Resolver></Target></Sesame>'
        )
        with pytest.raises(ParseError, match='entity declarations'):
            _parse_sesame_coords(xxe_xml)

    def test_query_ucac4_ucac5_sdss16_mocked(self, monkeypatch):
        from types import SimpleNamespace

        ucac4_xml = self._make_votable_bytes(
            ['ucacid', 'raj2000', 'dej2000', 'pmra', 'pmde', 'cepra',
             'magB', 'sigmagB', 'magV', 'sigmagV', 'magK_s', 'sigmagK_s', 'objt'],
            ['char', 'double', 'double', 'double', 'double', 'double',
             'float', 'float', 'float', 'float', 'float', 'float', 'short'],
            ['', 'deg', 'deg', 'deg / yr', 'deg / yr', 'yr',
             'mag', 'mag', 'mag', 'mag', 'mag', 'mag', ''],
            [['UCAC4-179-000175', 2.7167, -54.2906, 1.0e-6, -2.0e-6, 2000.5,
              11.2, 0.03, 10.7, 0.04, 9.8, 0.02, 0]],
        )
        ucac5_xml = self._make_votable_bytes(
            ['source_id', 'ra', 'dec', 'pmra', 'pmde', 'gmag', 'umag', 'nu1'],
            ['long', 'double', 'double', 'double', 'double',
             'float', 'float', 'short'],
            ['', 'deg', 'deg', 'deg / yr', 'deg / yr', 'mag', 'mag', ''],
            [[4923784386836902144, 2.7167, -54.2906, 2.0e-6, 1.0e-6,
              10.5, 11.1, 7]],
        )
        empty_xml = self._make_votable_bytes([], [], [], [])

        sdss_csv = (
            '#Table1\n'
            'objID,ra,dec,mjd,mode,class,clean,flags,psfMag_g,psfMagErr_g,run\n'
            '1237668298202021963,180.0008,20.0014,53500,1,6,1,202312,14.67,0.02,5322\n'
        )
        sdss_schema_csv = '#Table1\nCOLUMN_NAME\nobjID\nra\ndec\npsfMag_g\n'

        tap_resps = [ucac4_xml, empty_xml, ucac5_xml, empty_xml]
        self._patch_http_get(
            monkeypatch, lambda url, params: SimpleNamespace(content=tap_resps.pop(0))
        )
        u4 = catalogs.ucac4((2.7167, -54.2906), '1 arcmin',
                            band=['B', 'V', 'K'], extra_columns=['objt'],
                            backend='gavo')
        assert_equal(u4.used_backend, 'gavo')
        assert_equal(u4.sources_id(), ['UCAC4 UCAC4-179-000175'])
        assert_almost_equal(u4.mag_list('B')[0], [11.2, 0.03], decimal=3)
        assert_almost_equal(u4.mag_list('V')[0], [10.7, 0.04], decimal=3)
        assert_almost_equal(u4.mag_list('K')[0], [9.8, 0.02], decimal=3)
        assert_almost_equal(u4.skycoord().pm_ra_cosdec.value[0], 3.6, decimal=3)
        assert_in('objt', u4.query_table.colnames)
        with pytest.raises(EmptyCatalogError, match='No sources found in'):
            catalogs.ucac4((2.7167, -54.2906), '1 arcmin',
                           band=['B'], backend='gavo')

        u5 = catalogs.ucac5((2.7167, -54.2906), '1 arcmin',
                            band=['G', 'f.'], extra_columns=['nu1'],
                            backend='gavo')
        assert_equal(u5.used_backend, 'gavo')
        assert_equal(u5.sources_id(), ['Gaia 4923784386836902144'])
        assert_almost_equal(u5.magnitude('G').nominal[0], 10.5, decimal=3)
        assert_almost_equal(u5.magnitude('f.').nominal[0], 11.1, decimal=3)
        assert_almost_equal(u5.skycoord().pm_ra_cosdec.value[0], 7.2, decimal=3)
        assert_in('nu1', u5.query_table.colnames)
        with pytest.raises(EmptyCatalogError, match='No sources found in'):
            catalogs.ucac5((2.7167, -54.2906), '1 arcmin',
                           band=['G'], backend='gavo')

        sdss_resps = [sdss_schema_csv, sdss_csv, '#Table1\nobjID,ra,dec\n']
        self._patch_http_get(
            monkeypatch, lambda url, params: SimpleNamespace(text=sdss_resps.pop(0))
        )
        assert_equal(
            catalogs.sdss16.available_columns(backend='skyserver'),
            ['objID', 'ra', 'dec', 'psfMag_g'],
        )
        sd = catalogs.sdss16((180.0, 20.0), '1 arcmin',
                             band=['g'], extra_columns=['run', 'p.objID'],
                             backend='skyserver')
        assert_equal(sd.used_backend, 'skyserver')
        assert_equal(sd.sources_id(), ['SDSS 1237668298202021963'])
        assert_almost_equal(sd.mag_list('g')[0], [14.67, 0.02], decimal=3)
        assert_in('run', sd.query_table.colnames)
        with pytest.raises(EmptyCatalogError, match='No sources found in'):
            catalogs.sdss16((180.0, 20.0), '1 arcmin',
                            band=['g'], backend='skyserver')

    def test_empty_catalog_error_vs_query_failure(self, monkeypatch):
        from astropop.catalogs import simbad as simbad_mod
        from astropop.catalogs.backends import VizierBackend, vizier as vizier_backend

        monkeypatch.setattr(vizier_backend, '_vizier_query_region', lambda *a, **kw: None)
        with pytest.raises(RuntimeError, match='An error occured during online query.') as exc_info:
            VizierBackend('B/denis/denis').query_region(
                SkyCoord(10.0, 20.0, unit='deg'), Angle('1 arcmin')
            )
        assert_false(isinstance(exc_info.value, EmptyCatalogError))

        class NoneBackendCatalog(SurveyCatalog):
            name = 'none_cat'
            backends = (VizierBackend('B/denis/denis'),)

            def _query_backend(self, backend):
                return None

        with pytest.raises(RuntimeError, match='An error occured during online query.') as v_exc:
            NoneBackendCatalog((10.0, 20.0), '1 arcmin', band=None)
        assert_false(isinstance(v_exc.value, EmptyCatalogError))

        monkeypatch.setattr(simbad_mod, 'astroquery_query', lambda *a, **kw: None)
        with pytest.raises(RuntimeError, match='No online catalog result found.') as s_exc:
            simbad_mod.SimbadCatalog((10.0, 20.0), '1 arcmin')
        assert_false(isinstance(s_exc.value, EmptyCatalogError))

    def test_apass10_gavo_tap_and_scs_fallback(self, monkeypatch):
        from types import SimpleNamespace
        from astropy.io import votable as _votable
        import io as _io

        def make_votable_bytes(table):
            buf = _io.BytesIO()
            _votable.from_table(table).to_xml(buf)
            return buf.getvalue()

        # Build a realistic GAVO apass.dr10 table with unitless ra/dec and
        # unsorted rows (farther source first) plus masked u/Y bands.
        tap_tbl = Table()
        tap_tbl['id'] = ['035-4611582', '035-2405358']
        tap_tbl['ra'] = [2.730734, 2.716718]
        tap_tbl['dec'] = [-54.291434, -54.29062]
        tap_tbl['nobs_b'] = [6, 14]
        tap_tbl['mag_b'] = MaskedColumn([17.82, 10.766], unit=u.mag)
        tap_tbl['err_mag_b'] = MaskedColumn([0.165, 0.038], unit=u.mag)
        tap_tbl['mag_v'] = MaskedColumn([16.812, 10.522], unit=u.mag)
        tap_tbl['err_mag_v'] = MaskedColumn([0.063, 0.118], unit=u.mag)
        tap_tbl['mag_u'] = MaskedColumn([0.0, 0.0], mask=[True, True], unit=u.mag)
        tap_tbl['err_mag_u'] = MaskedColumn([0.0, 0.0], mask=[True, True], unit=u.mag)
        tap_tbl['mag_g'] = MaskedColumn([17.481, 10.773], unit=u.mag)
        tap_tbl['err_mag_g'] = MaskedColumn([0.093, 0.136], unit=u.mag)
        tap_tbl['mag_r'] = MaskedColumn([16.519, 10.528], unit=u.mag)
        tap_tbl['err_mag_r'] = MaskedColumn([0.077, 0.143], unit=u.mag)
        tap_tbl['mag_i'] = MaskedColumn([16.014, 10.566], unit=u.mag)
        tap_tbl['err_mag_i'] = MaskedColumn([0.229, 0.177], unit=u.mag)
        tap_tbl['mag_z_s'] = MaskedColumn([0.0, 10.748], mask=[True, False], unit=u.mag)
        tap_tbl['err_mag_z_s'] = MaskedColumn([0.0, 0.061], mask=[True, False], unit=u.mag)
        tap_tbl['mag_y'] = MaskedColumn([0.0, 0.0], mask=[True, True], unit=u.mag)
        tap_tbl['err_mag_y'] = MaskedColumn([0.0, 0.0], mask=[True, True], unit=u.mag)

        schema_tbl = Table({'column_name': list(tap_tbl.colnames)})
        empty_tbl = tap_tbl[:0].copy()

        seen_requests = []

        def fake_get(url, params):
            seen_requests.append((url, dict(params)))
            if 'tap_schema.columns' in params.get('QUERY', ''):
                return SimpleNamespace(content=make_votable_bytes(schema_tbl))
            if params.get('SR') == '0.0':
                return SimpleNamespace(content=make_votable_bytes(empty_tbl))
            return SimpleNamespace(content=make_votable_bytes(tap_tbl))

        self._patch_http_get(monkeypatch, fake_get)

        assert_equal(catalogs.get_catalog('apass10'), catalogs.APASS10Catalog)
        assert_equal(catalogs.apass10.available_backends(), ('gavo', 'gavo_scs'))
        assert_in('apass10', catalogs.apass10.help())
        assert_in('2018AAS...23222306H', catalogs.apass10.help())

        # Schema inspection on primary GAVO TAP and explicit gavo_scs.
        cols_tap = catalogs.apass10.available_columns()
        assert_in('mag_z_s', cols_tap)
        cols_scs = catalogs.apass10.available_columns(backend='gavo_scs')
        assert_in('mag_z_s', cols_scs)

        # Primary GAVO TAP query with all bands and extra_columns.
        seen_requests.clear()
        cat = catalogs.apass10((2.716748, -54.290647), '2 arcmin',
                               band='all', extra_columns=['nobs_b'])
        assert_equal(cat.used_backend, 'gavo')
        assert_equal(len(cat), 2)
        # Sorted by angular separation: 035-2405358 is closer than 035-4611582.
        assert_equal(cat.sources_id(), ['APASS 035-2405358', 'APASS 035-4611582'])
        assert_equal(cat.query_table['ra'].unit, u.deg)
        assert_equal(cat.query_table['dec'].unit, u.deg)
        assert_in('nobs_b', cat.query_table.colnames)
        assert_almost_equal(cat.mag_list('B')[0], [10.766, 0.038], decimal=3)
        assert_almost_equal(cat.mag_list('V')[0], [10.522, 0.118], decimal=3)
        assert_almost_equal(cat.mag_list('g')[0], [10.773, 0.136], decimal=3)
        assert_almost_equal(cat.mag_list('z_s')[0], [10.748, 0.061], decimal=3)
        assert_true(np.isnan(cat.magnitude('u').nominal[0]))
        assert_true(np.isnan(cat.magnitude('Y').nominal[0]))
        # Verify ADQL requested only needed columns + extra_columns.
        adql = seen_requests[0][1]['QUERY']
        assert_in('FROM apass.dr10', adql)
        assert_in('mag_b, err_mag_b', adql)
        assert_in('mag_z_s, err_mag_z_s', adql)
        assert_in('nobs_b', adql)

        # Subset band query selects only requested bands in ADQL.
        seen_requests.clear()
        cat_bv = catalogs.apass10((2.716748, -54.290647), '2 arcmin',
                                  band=['B', 'V'])
        adql_bv = seen_requests[0][1]['QUERY']
        assert_in('SELECT id, ra, dec, mag_b, err_mag_b, mag_v, err_mag_v FROM apass.dr10', adql_bv)
        assert_not_in('mag_z_s', adql_bv)
        assert_equal(cat_bv.filters, ['B', 'V'])

        # Automatic fallback from GAVO TAP to GAVO ConeSearch on TAP failure.
        def tap_fail_scs_ok(url, params):
            if '/tap/sync' in url:
                raise TimeoutError('GAVO TAP timed out')
            return SimpleNamespace(content=make_votable_bytes(tap_tbl))

        self._patch_http_get(monkeypatch, tap_fail_scs_ok)
        cat_fb = catalogs.apass10((2.716748, -54.290647), '2 arcmin', band=['B', 'V'])
        assert_equal(cat_fb.used_backend, 'gavo_scs')
        assert_equal(cat_fb.sources_id(), ['APASS 035-2405358', 'APASS 035-4611582'])
        assert_almost_equal(cat_fb.mag_list('V')[0], [10.522, 0.118], decimal=3)

        # Explicit gavo_scs backend and EmptyCatalogError on empty response.
        self._patch_http_get(
            monkeypatch,
            lambda url, params: SimpleNamespace(content=make_votable_bytes(empty_tbl))
        )
        with pytest.raises(EmptyCatalogError, match='No sources found in'):
            catalogs.apass10((0.0, 0.0), '1 arcsec', band=['V'], backend='gavo_scs')
