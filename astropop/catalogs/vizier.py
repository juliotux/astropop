# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""Query and match objects in Vizier catalogs."""

from __future__ import annotations

import typing as _t
from inspect import cleandoc as _cleandoc
import numpy.typing as _npt
from astropy import units as _u
from astropy.table import Table as _Table
from ..math import QFloat
from .._typing import PathLike as _PathLike

from os import path
from pathlib import Path
import numpy as np
import yaml
from astropy.coordinates import Angle, SkyCoord
from astroquery.vizier import Vizier
from astropy.time import Time

from ._archive_backends import (
    available_columns_with_fallback,
    query_alternative_backend,
    query_with_vizier_fallback,
    validate_backend,
)
from ._sources_catalog import _OnlineSourcesCatalog, SourcesCatalog
from ._online_tools import (
    _append_unique_columns,
    _ClassOrInstanceMethod,
    _column_quantity,
    _create_astroquery_client,
    _masked_to_float,
    _normalize_extra_columns,
)
from ..py_utils import string_fix
from ..math import qfloat


__all__ = ['VizierSourcesCatalog', 'list_vizier_catalogs']

_VIZIER_CATALOG_CLASSES: dict[str, type[VizierSourcesCatalog]] = {}


def _print_help(
    name: str,
    conf: _t.Mapping[str, _t.Any],
    available_filters: _t.Sequence[str] | None,
) -> str:
    """Print the help for a catalog."""
    help = f"{name}: {conf['description']}\n"
    help += f"bibcode: {conf['bibcode']}\n\n"
    if available_filters:
        help += "Available filters are:\n"
        for i in conf['available_filters']:
            help += f"  - {i}: {conf['available_filters'][i]}\n"
    else:
        help += "This catalog has no photometric information."
    return help


class VizierSourcesCatalog(_OnlineSourcesCatalog):
    """Sources catalog from the VizieR service [1]_. See `help()` for details.

    Parameters
    ----------
    config_file
        YAML configuration file containing the parameters to be used
        for catalog queries, like table id, column names, etc.
    center
        The center of the search field.
        If ``center`` is a string, it can be an object name or a string
        containing the object coordinates. If it is a tuple, it must be
        ``(ra, dec)`` coordinates, in sexagesimal or decimal degrees format.
    radius
        Required cone-search radius; `None` is not supported. Numeric values
        are degrees. Strings must include angular units understood by
        `~astropy.coordinates.Angle`; angular Quantities are also accepted.
    band
        Filters to query photometric information. If `None`, photometric
        information is disabled. If ``'all'`` (default), all available
        filters are queried. If a list, all listed filters are queried.
    find_mirror
        If `True`, ask Astroquery to select the fastest available VizieR mirror
        (and SIMBAD mirror when resolving object-name centers). Requires
        ``astroquery>=0.4.12``; older versions emit a warning and use the
        default servers. Default is `False`.
    backend
        Query backend selector: ``'auto'`` (default), ``'vizier'``, or
        ``'alternative'``. With ``'auto'``, catalogs that have an official
        non-VizieR archive backend (``apass9``, ``tycho2``, ``hip``, ``twomass``,
        ``wise``, ``allwise``, ``gsc242``, ``skymapper``, ``ps1``, and
        ``gaia_syntphot``) automatically fall back to that archive if VizieR
        fails or returns an empty result. ``'vizier'`` forces VizieR only, and
        ``'alternative'`` queries the archive backend directly.
    extra_columns
        Optional column name or sequence of extra column names to include
        in the query table beyond the catalog's default columns and requested
        ``band`` magnitudes. Columns are retained on ``query_table``.

    Raises
    ------
    ValueError
        If a ``band`` not available in the filters is passed, ``backend``
        is invalid or unsupported for the catalog, or ``extra_columns``
        contains non-string/empty entries.

    References
    ----------
    .. [1] Ochsenbein, F., Bauer, P., & Marcout, J. (2000), "The VizieR
       database of astronomical catalogues", Astronomy and Astrophysics
       Supplement Series, 143, 23-32, :doi:`10.1051/aas:2000169`,
       :bibcode:`2000A&AS..143...23O`.
    """

    _catalog_name: str | None = None
    _table: str | None = None

    def __init__(
        self,
        config_file: _PathLike,
        center: SkyCoord | str | bytes | _t.Sequence[float | str] | _npt.NDArray,
        radius: float | str | bytes | Angle | _u.Quantity,
        band: str | _t.Sequence[str] | None='all',
        *,
        find_mirror: bool=False,
        backend: _t.Literal['auto', 'vizier', 'alternative']='auto',
        extra_columns: _t.Sequence[str] | str | None=None,
    ) -> None:
        """Load the YAML schema, configure VizieR and query the requested field."""
        self.name = path.splitext(path.basename(config_file))[0]
        self._backend = validate_backend(backend, self.name)
        self._extra_columns = _normalize_extra_columns(extra_columns)
        with open(config_file, 'r', encoding='utf-8') as f:
            self._conf = yaml.safe_load(f)
        self._table = self._conf['table']
        self._available_filters = self._get_available_filters()

        super().__init__(center, radius, band=band, find_mirror=find_mirror)

    @property
    def extra_columns(self) -> list[str]:
        """Return requested extra query column names."""
        return list(self._extra_columns)

    @_ClassOrInstanceMethod
    def available_columns(
        cls,
        backend: _t.Literal['auto', 'vizier', 'alternative'] | None=None,
        *,
        find_mirror: bool=False,
    ) -> list[str]:
        """List available column names on VizieR or its alternative backend."""
        if isinstance(cls, VizierSourcesCatalog):
            catalog_name = cls.name
            table = cls._table
            resolved_backend = cls._backend if backend is None else backend
            resolved_mirror = find_mirror or cls._find_mirror
        else:
            catalog_name = cls._catalog_name or ''
            table = cls._table
            resolved_backend = 'auto' if backend is None else backend
            resolved_mirror = find_mirror

        if not table or not catalog_name:
            raise ValueError(
                'Call available_columns() on a packaged catalog class '
                '(e.g. vizier.ps1.available_columns()) or a catalog instance.'
            )
        return available_columns_with_fallback(
            catalog_name,
            table,
            resolved_backend,
            find_mirror=resolved_mirror,
        )

    def _get_available_filters(self) -> list[str] | None:
        """Get the available filters."""
        filters = self._conf.get('available_filters', None)
        if filters is None:
            return
        return list(filters.keys())

    def _get_mag_columns(
        self,
        filters: _t.Sequence[str] | None=None,
    ) -> list[str]:
        """Expand configured magnitude and error templates for requested bands."""
        if filters is None:
            filters = self.filters
        mag_conf = self._conf.get('magnitudes')
        mag_cols: list[str] = []
        if mag_conf is not None and filters:
            mag_key = mag_conf.get('mag_column', None)
            if mag_key is not None:
                mag_cols.extend([mag_key.format(band=i) for i in filters])
            err_mag_key = mag_conf.get('err_mag_column', None)
            if err_mag_key is not None:
                mag_cols.extend([err_mag_key.format(band=i) for i in filters])
        return mag_cols

    def _filter_magnitudes(self, query: _Table, band: str) -> QFloat:
        """Get the qfloat magnitudes."""
        mag_conf = self._conf['magnitudes']
        mag_key = mag_conf['mag_column'].format(band=band)
        err_mag_template = mag_conf.get('err_mag_column')

        unit = query[mag_key].unit
        if unit is None or isinstance(unit, _u.UnrecognizedUnit):
            unit = _u.mag
        mag = _masked_to_float(query[mag_key])
        mag_err = None
        if err_mag_template is not None:
            err_mag_key = err_mag_template.format(band=band)
            if err_mag_key in query.colnames:
                err_col = query[err_mag_key]
                err_unit = getattr(err_col, 'unit', None)
                if err_col.dtype.kind in ('U', 'S', 'O'):
                    vals = [string_fix(i) if not np.ma.is_masked(i) else ''
                            for i in err_col]
                    mag_err = np.array([float(i) if i != '' else np.nan
                                        for i in vals], dtype=float)
                else:
                    mag_err = _masked_to_float(err_col)
                if str(err_unit) == 'cmag':
                    mag_err = mag_err / 100.0
        return qfloat(mag, uncertainty=mag_err, unit=unit)

    def _filter_coordinates(
        self,
        query: _Table,
        obstime: Time | None,
        frame: str,
    ) -> SkyCoord:
        """Get the SkyCoord coordinates."""
        coord_conf = self._conf['coordinates']
        rakey = coord_conf['ra_column']
        deckey = coord_conf['dec_column']
        ra = _column_quantity(query[rakey], _u.deg)
        dec = _column_quantity(query[deckey], _u.deg)
        if 'pm_ra_column' in coord_conf and 'pm_dec_column' in coord_conf:
            pmrakey = coord_conf['pm_ra_column']
            pmdeckey = coord_conf['pm_dec_column']
            pmra = _column_quantity(query[pmrakey], _u.mas / _u.yr)
            pmdec = _column_quantity(query[pmdeckey], _u.mas / _u.yr)
            return SkyCoord(ra, dec, frame=frame, obstime=obstime,
                            pm_ra_cosdec=pmra, pm_dec=pmdec)
        return SkyCoord(ra, dec, frame=frame, obstime=obstime)

    def _filter_ids(self, query: _Table) -> list[str]:
        """Get the id names for the objects."""
        ids_conf = self._conf.get('ids', None)
        if not ids_conf:
            return ['']*len(query)

        prepend = ids_conf.get('prepend', None)
        id_key = ids_conf.get('column', None)
        if id_key is None:
            return ['']*len(query)

        def _clean_id(value: _t.Any) -> str:
            if value is None or np.ma.is_masked(value):
                return ''
            return string_fix(value)

        if not np.isscalar(id_key):
            sep = ids_conf.get('separator', '-')
            cols = list(id_key)
            ids = [
                '' if any(p == '' for p in parts) else sep.join(parts)
                for parts in ([_clean_id(row[col]) for col in cols]
                              for row in query[cols])
            ]
        else:
            ids = [_clean_id(i) for i in query[id_key]]

        if prepend:
            ids = [f'{prepend} {i}' if i else '' for i in ids]
        return ids

    def _filter_epoch(self, query: _Table) -> Time | None:
        """Get the epoch for the coordinates."""
        ep = self._conf.get('epoch', None)
        if ep is None:
            # when no epoch information is available
            return
        if 'value' in ep:
            # fixed value
            return Time(ep['value'], format=ep['format'])
        if 'column' in ep:
            # value from
            column = np.atleast_1d(ep['column'])
            for i in column:
                if i in query.colnames:
                    col = query[i]
                    if col.dtype.kind in ('i', 'u', 'f'):
                        vals = _masked_to_float(col)
                        invalid = ~np.isfinite(vals)
                        if np.any(invalid):
                            if np.all(invalid):
                                return None
                            safe = np.where(invalid, 0.0, vals)
                            return Time(np.ma.array(safe, mask=invalid),
                                        format=ep['format'])
                        return Time(vals, format=ep['format'])
                    return Time(col, format=ep['format'])

    def _setup_catalog(self) -> None:
        """Configure the VizieR table and columns without a client-side row limit."""
        if self._backend == 'alternative':
            self._v = None
            return
        raw_columns = _append_unique_columns(
            list(self._conf['columns']) + self._get_mag_columns(self.filters),
            self._extra_columns,
        )
        original_names = {alias: original for original, alias in
                          self._conf.get('column_aliases', {}).items()}
        self._columns = [original_names.get(column, column)
                         for column in raw_columns]
        self._v = _create_astroquery_client(
            Vizier,
            catalog=self._table,
            columns=self._columns,
            find_mirror=self._find_mirror,
        )
        self._v.ROW_LIMIT = -1

    def _query_backend_table(self) -> _Table:
        """Fetch raw query rows from VizieR and/or the alternative backend."""
        return query_with_vizier_fallback(
            self.name,
            self._backend,
            self._v,
            self._center,
            self._radius,
            lambda: query_alternative_backend(
                self.name,
                self._center,
                self._radius,
                self.filters,
                extra_columns=self._extra_columns,
            ),
        )

    def _do_query(self) -> None:
        """Query VizieR (or alternative archive) and populate the catalog.

        Rename configured column aliases before extracting identifiers, photometry,
        coordinates and epoch. An empty table raises RuntimeError.
        """
        table = self._query_backend_table()
        if table is None or len(table) == 0:
            raise RuntimeError('An error occured during online query.')
        self._query = table
        # Recent Astroquery keeps the original VizieR column names instead
        # of converting punctuation and leading digits to underscores.
        for original, alias in self._conf.get('column_aliases', {}).items():
            if original in self._query.colnames and alias not in self._query.colnames:
                self._query.rename_column(original, alias)
        ids = self._filter_ids(self._query)

        # perform magnitude filtering only if available
        mag = {}
        for filt in self.filters:
            mag[filt] = self._filter_magnitudes(self._query, filt)

        obstime = self._filter_epoch(self._query)
        frame = self._conf['coordinates'].get('frame', 'icrs')
        sk = self._filter_coordinates(self._query, obstime, frame)

        SourcesCatalog.__init__(self, sk, ids=ids, mag=mag)

    def help(self) -> str:
        """Print the help for the catalog."""
        return _print_help(self.name, self._conf, self._available_filters)


def list_vizier_catalogs() -> str:
    """Describe the bundled VizieR catalog configurations.

    Returns
    -------
    catalogs
        ReStructuredText containing catalog names, bibliographic references and
        descriptions loaded from the local YAML files. No online query is made.

    Examples
    --------
    >>> from astropop.catalogs.vizier import list_vizier_catalogs

    >>> # This inspects local definitions without contacting VizieR.
    >>> descriptions = list_vizier_catalogs()
    >>> print('ucac4' in descriptions, 'apass9' in descriptions)
    True True
    """
    root = Path(__file__).resolve().parent / 'vizier_catalogs'
    catalogs = 'Available pre-configured Vizier catalogs are:\n'
    for yml_path in sorted(root.glob('*.yml')):
        with open(yml_path, 'r', encoding='utf-8') as f:
            y = yaml.safe_load(f)
            catalogs += f'    `{yml_path.stem}`:'
            catalogs += f' :bibcode:`{y.get("bibcode", "")}`\n'
            catalogs += f'         {y.get("description", "")}\n'
    return catalogs


list_vizier_catalogs.__doc__ = (_cleandoc(list_vizier_catalogs.__doc__)
                               + "\n\nNotes\n-----\n" + list_vizier_catalogs())


def __getattr__(name: str) -> type[VizierSourcesCatalog]:
    """Create a catalog subclass for a bundled configuration name.

    The returned class binds the corresponding YAML file and exposes catalog
    help without querying a field. Unknown names raise AttributeError.
    """
    cached = _VIZIER_CATALOG_CLASSES.get(name)
    if cached is not None:
        return cached

    filename = path.join(path.dirname(__file__), f'vizier_catalogs/{name}.yml')
    if path.exists(filename):
        class NewViz(VizierSourcesCatalog):
            """Bind a bundled YAML configuration to the VizieR catalog interface."""
            def __init__(self, *args: _t.Any, **kwargs: _t.Any) -> None:
                """Query the configured catalog with the supplied field arguments."""
                super(NewViz, self).__init__(filename, *args, **kwargs)

        with open(filename, 'r', encoding='utf-8') as f:
            conf = yaml.safe_load(f)
        available_filters = conf.get('available_filters', None)
        if available_filters:
            available_filters = list(available_filters.keys())

        # help function accessed before instance creation
        def help() -> str:
            """Format the bound catalog description and available photometric bands."""
            return _print_help(name, conf, available_filters)

        NewViz.__name__ = name
        NewViz.__qualname__ = name
        NewViz.__module__ = __name__
        NewViz._catalog_name = name
        NewViz._table = conf['table']
        NewViz.__doc__ = f"``{name}`` Vizier catalog."
        NewViz.help = staticmethod(help)
        NewViz.__doc__ += VizierSourcesCatalog.__doc__
        _VIZIER_CATALOG_CLASSES[name] = NewViz
        return NewViz
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')
