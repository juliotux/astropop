"""Module to manage and classify fits files."""

from __future__ import annotations

import fnmatch
import json
import os
import sqlite3 as sql
import typing as _t
from pathlib import Path

import numpy as np
import numpy.typing as _npt
from astropy.io import fits
from astropy.table import Column, Table

from ._sqlite import _ID_KEY, _SQLiteDatabase, _SQLiteTable
from ._typing import ImageHDU as _ImageHDU
from ._typing import PathLike as _PathLike
from .fits_utils import _fits_extensions, _fits_extensions_with_compress
from .framedata import FrameData, check_framedata
from .logger import logger

_Extension = int | str | tuple[str, int]

__all__ = ['FitsFileGroup', 'list_fits_files']


def list_fits_files(location: _PathLike, fits_extensions: str | _t.Iterable[str] | None = None,
                    glob_include: str | _t.Iterable[str] | None = None,
                    glob_exclude: str | _t.Iterable[str] | None = None) -> list[str]:
    """List FITS files recursively under ``location``.

    Parameters
    ----------
    location
        Main directory to look for the files. Files will be listed recursively.
    fits_extensions
        FITS filename extensions to search for. Default is `None`, which uses
        ``['.fits', '.fts', '.fit', '.fz']``.
    glob_include
        Shell-style pattern (or sequence of patterns) matched against full
        discovered paths to include. Default is `None`.
    glob_exclude
        Shell-style pattern (or sequence of patterns) matched against full
        discovered paths to exclude. Default is `None`.

    Returns
    -------
    result
        Sorted list of matching file paths.

    Examples
    --------
    >>> from pathlib import Path
    >>> from tempfile import TemporaryDirectory
    >>> import numpy as np
    >>> from astropy.io import fits
    >>> from astropop.file_collection import list_fits_files
    >>> with TemporaryDirectory() as directory:
    ...     filename = Path(directory) / 'bias.fits'
    ...     fits.writeto(filename, np.zeros((2, 2)))
    ...     print([Path(name).name for name in list_fits_files(directory)])
    ['bias.fits']
    """
    exts = _as_pattern_tuple(_fits_extensions if fits_extensions is None else fits_extensions)
    if not exts:
        return []

    includes = None if glob_include is None else _as_pattern_tuple(glob_include)
    excludes = None if glob_exclude is None else _as_pattern_tuple(glob_exclude)

    loc_str = os.fspath(location)
    matched: list[str] = []
    # Scan once for all extensions instead of repeating a recursive glob for
    # each suffix. Keep location literal so names such as night[1] are not
    # interpreted as glob patterns.
    # Unlike recursive glob, os.walk includes hidden files/directories and
    # does not descend into symlinked subdirectories with followlinks=False.
    for root, _, filenames in os.walk(loc_str):
        for name in filenames:
            # Extensions are literal suffixes; only include/exclude options
            # use shell-style patterns, matched against the full path below.
            if not name.endswith(exts):
                continue
            filepath = os.path.join(root, name)
            if _matches_file_patterns(filepath, includes, excludes):
                matched.append(filepath)

    return sorted(matched)


def _as_pattern_tuple(patterns: str | _t.Iterable[str]) -> tuple[str, ...]:
    """Treat a string as one pattern and consume other iterables once."""
    if isinstance(patterns, str):
        return (patterns,)
    return tuple(patterns)


def _matches_file_patterns(filepath: str, includes: tuple[str, ...] | None,
                           excludes: tuple[str, ...] | None) -> bool:
    """Apply inclusion and exclusion patterns to a full discovered path."""
    # Include patterns combine with OR; any exclusion vetoes the path.
    # None means no inclusion filter, whereas an empty tuple includes nothing.
    if includes is not None and not any(fnmatch.fnmatch(filepath, pat) for pat in includes):
        return False
    if excludes is not None and any(fnmatch.fnmatch(filepath, pat) for pat in excludes):
        return False
    return True


_headers = 'headers'
_metadata = 'astropop_metadata'
_files_col = '__file'
_JSON_PREFIX = 'json:'


def _normalize_str_or_list(value: str | _t.Iterable[str] | None) -> str | list[str] | None:
    """Preserve None or str; materialize other iterables as a list."""
    if value is None or isinstance(value, str):
        return value
    return list(value)


def _encode_meta(value: object) -> str | int | bool | None:
    """Serialize scalar or sequence metadata into a single SQLite cell."""
    if value is None or isinstance(value, (bool, int)):
        return value
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, str) and not value.startswith(_JSON_PREFIX):
        return value
    if isinstance(value, tuple):
        return _JSON_PREFIX + json.dumps({'tuple': list(value)})
    if isinstance(value, str):
        return _JSON_PREFIX + json.dumps({'str': value})
    return _JSON_PREFIX + json.dumps({'list': list(_t.cast(_t.Iterable[object], value))})


def _decode_meta(value: object) -> _t.Any:
    """Deserialize a metadata cell written by `_encode_meta` or legacy DBs."""
    if isinstance(value, str) and value.startswith(_JSON_PREFIX):
        payload = json.loads(value[len(_JSON_PREFIX):])
        if 'tuple' in payload:
            return tuple(payload['tuple'])
        if 'str' in payload:
            return payload['str']
        return payload['list']
    return value


class FitsFileGroup():
    """Manage and filter groups of FITS files by header keywords.

    Parameters
    ----------
    location
        Directory to scan recursively. Mutually exclusive with ``files``.
    files
        Explicit file list. Mutually exclusive with ``location``. With neither
        supplied, reopen ``database`` if present, or create an empty group.
    ext
        FITS extension to be used. Default is 0.
    compression
        If True, add compression file name extensions to the list of
        extensions to be searched. Default is False.
    database
        SQLite database to be used to store the information. Default is
        ':memory:', which means that the database will be stored in memory.
    glob_include : str or list of str, optional
        Shell-style pattern (or sequence of patterns) matched against full
        discovered paths to include. Default is None. Used when scanning
        ``location``.
    glob_exclude : str or list of str, optional
        Shell-style pattern (or sequence of patterns) matched against full
        discovered paths to exclude. Default is None. Used when scanning
        ``location``.
    fits_ext : str or list of str, optional
        FITS filename extensions to search for. Default is None, which uses
        ``['.fits', '.fts', '.fit', '.fz']`` (plus compressed variants when
        ``compression=True``).
    show_progress_bar : bool, optional
        If True, show a progress bar while reading the files. Default is
        False. Requires ``tqdm`` module.
    update : bool, optional
        If True, rebuild an existing SQLite database index immediately upon
        initialization. Default is False.

    Raises
    ------
    ValueError
        If both ``location`` and ``files`` are specified, or if an unknown
        keyword argument is passed.

    Examples
    --------
    >>> from pathlib import Path
    >>> from tempfile import TemporaryDirectory
    >>> import numpy as np
    >>> from astropy.io import fits
    >>> from astropop.file_collection import FitsFileGroup
    >>> with TemporaryDirectory() as directory:
    ...     filename = Path(directory) / 'science.fits'
    ...     fits.writeto(filename, np.ones((2, 2)),
    ...                  fits.Header({'FILTER': 'R'}))
    ...     # Index headers in memory, then select files by filter.
    ...     group = FitsFileGroup(files=[str(filename)])
    ...     red = group.filtered({'FILTER': 'R'})
    ...     print(len(red), [Path(name).name for name in red.files])
    1 ['science.fits']
    """

    def __init__(self, location: _PathLike | None = None, files: _t.Sequence[_PathLike] | None = None,
                 ext: _Extension = 0, compression: bool = False, database: _PathLike = ':memory:',
                 **kwargs: _t.Any) -> None:
        """Open the summary database and load the selected FITS headers."""
        self._ext = ext
        self._extensions = _normalize_str_or_list(kwargs.pop('fits_ext', None))
        self._include = _normalize_str_or_list(kwargs.pop('glob_include', None))
        self._exclude = _normalize_str_or_list(kwargs.pop('glob_exclude', None))
        self._progress = bool(kwargs.pop('show_progress_bar', False))
        update = bool(kwargs.pop('update', False))

        for i in kwargs.keys():
            raise ValueError('Unknown parameter: {}'.format(i))

        # Create or open the SQLite database directly via stdlib sqlite3.
        self._db = _SQLiteDatabase(database)
        if database == ':memory:':
            self._db_dir = None
        else:
            self._db_dir = Path(database).resolve().parent

        self._read_db(files, location, compression, update)

    def _list_files(self, files: _t.Sequence[_PathLike] | None, location: _PathLike | None,
                    compression: bool) -> _t.Sequence[_PathLike]:
        """Resolve explicit files or scan a directory using the configured
        filters.

        Files and location are mutually exclusive. With neither supplied,
        return an
        empty list. Compression controls the default extensions used for
        scanning.
        """
        extensions = self._extensions
        if extensions is None:
            if compression:
                extensions = _fits_extensions_with_compress
            else:
                extensions = _fits_extensions

        if files is not None and location is not None:
            raise ValueError('You can only specify either files or location.')
        if files is None and location is not None:
            files = list_fits_files(location, extensions, self._include, self._exclude)
        if files is None:
            files = []
        return files

    def _read_db(self, files: _t.Sequence[_PathLike] | None, location: _PathLike | None, compression: bool | None,
                 update: bool = False) -> None:
        """Read the database and generate the summary if needed."""
        initialized = _metadata in self._db.table_names
        if location is not None:
            location = os.fspath(location)

        if not initialized:
            comp_init = False if compression is None else bool(compression)
            self._db.add_table(_metadata)
            self._db.add_rows(
                _metadata, {
                    'GLOB_INCLUDE': _encode_meta(self._include), 'GLOB_EXCLUDE': _encode_meta(
                        self._exclude), 'LOCATION': location, 'COMPRESSION': comp_init, 'EXT': _encode_meta(self._ext),
                    'FITS_EXT': _encode_meta(self._extensions)
                }, add_columns=True)

        self._include = _decode_meta(self._db[_metadata, 'glob_include'][0])
        self._exclude = _decode_meta(self._db[_metadata, 'glob_exclude'][0])
        self._extensions = _decode_meta(self._db[_metadata, 'fits_ext'][0])
        self._ext = _decode_meta(self._db[_metadata, 'ext'][0])
        self._location = self._db[_metadata, 'location'][0]
        self._compression = bool(self._db[_metadata, 'compression'][0])
        self._table = _SQLiteTable(self._db, _headers)

        if not initialized:
            self.update(files, location, self._compression)
        elif update:
            self.update(files, location, True if compression else None)

    @property
    def files(self) -> list[str]:
        """List files in the group."""
        return [self.full_path(i) for i in self.values(_files_col)]

    @property
    def summary(self) -> Table:
        """Get a readonly table with summary of the fits files."""
        return self._table.as_table()

    @property
    def keys(self) -> list[str]:
        """List the keywords of the headers table."""
        return self._table.column_names

    def __copy__(self, indexes: _t.Sequence[int] | _npt.NDArray | None = None) -> FitsFileGroup:
        """Copy the current instance to a new object."""
        if indexes is None:
            db = self._db.copy()
        else:
            db = self._db.copy(indexes={_headers: indexes})

        nfg = object.__new__(FitsFileGroup)
        nfg._db = db
        nfg._db_dir = self._db_dir  # need to keep the db_dir for the iterators
        nfg._progress = self._progress
        nfg._read_db(None, None, None, False)
        return nfg

    def __len__(self) -> int:
        """Get the number of files in the group."""
        return len(self._table)

    def filtered(self, keywords: _t.Mapping[str, object]) -> FitsFileGroup:
        """Create a new `FitsFileGroup` with only files matching all keyword
        values.

        Header keyword matching is case-insensitive and combines multiple
        entries with logical AND.

        Parameters
        ----------
        keywords
            Mapping of header keyword names to required values.

        Returns
        -------
        result
            A new `FitsFileGroup` with only the files that match the
            keywords.

        Raises
        ------
        KeyError
            If any requested keyword is absent from the indexed summary table.
        """
        try:
            indexes = self._table.select(columns=[_ID_KEY], where=keywords)
        except sql.OperationalError:
            indexes = []
        if len(indexes) == 0:
            return self.__copy__(indexes=[])
        indexes = np.array(indexes).ravel() - 1
        return self.__copy__(indexes)

    def group_by(self, keywords: str | _t.Sequence[str]) -> _t.Iterator[FitsFileGroup]:
        """Create FitsFileGroups grouped by keywords.

        Parameters
        ----------
        keywords
            List of exact column names from ``summary.colnames`` used to group
            the files. Names are case-sensitive and may differ in case from
            FITS header keywords (for example, ``filter``).

        Yields
        ------
        item
            A new FitsFileGroup with only the files that match the
            keywords.
        """
        summary = self.summary
        id_key = 'id'
        while id_key in summary.colnames:
            id_key += '_'
        summary.add_column(Column(np.arange(len(summary))), name=id_key)

        grouped = summary.group_by(keywords)
        for g in grouped.groups:
            yield self.__copy__(indexes=list(g[id_key]))

    def update(self, files: _t.Sequence[_PathLike] | None = None, location: _PathLike | None = None,
               compression: bool | None = None) -> None:
        """Rebuild the database index from the selected FITS files.

        Unreadable files are logged and skipped rather than aborting the scan.

        Parameters
        ----------
        files
            Explicit list of FITS files to index. Mutually exclusive with
            ``location``.
        location
            Directory to scan for FITS files when ``files`` is not provided.
            Defaults to the group's stored ``location``.
        compression
            If `True`, include compressed FITS extensions when scanning a
            directory. Defaults to the group's stored ``compression`` setting.
        """
        if _headers in self._db.table_names:
            self._db.drop_table(_headers)

        self._db.add_table(_headers)
        if files is None and location is None:
            location = self._location
        if compression is None:
            compression = self._compression
        resolved_files = self._list_files(files, location, compression)
        if self._progress:
            from tqdm.contrib import tenumerate as enum
        else:
            enum = enumerate
        for i, f in enum(resolved_files):
            try:
                self.add_file(f)
            except Exception as e:
                # just log error instead of raise an exception
                logger.error('Error reading file %s: %s', f, e)

    def values(self, keyword: str, unique: bool = False) -> list[_t.Any]:
        """Return the values of a keyword in the summary.

        Parameters
        ----------
        keyword
            Header keyword or summary column name.
        unique
            If True, return only unique values via `set` (file order is not
            preserved).

        Returns
        -------
        result
            List of values for the keyword.
        """
        vals = self._table[keyword].values
        if unique:
            vals = list(set(vals))
        return vals

    def add_column(self, name: str, values: _t.Sequence[object] | None = None) -> None:
        """Add a new column to the summary.

        Parameters
        ----------
        name
            Name of the column.
        values
            List of values for the column. If None, the column is
            initialized with null values.
        """
        self._table.add_column(name, data=values)

    def add_file(self, file: _PathLike) -> None:
        """Add a FITS file to the group and index its header.

        Parameters
        ----------
        file
            Path to the FITS file. For a disk-backed database, the path is
            stored relative to the database directory.
        """
        with fits.open(file) as hdul:
            # Integer/name selectors return one HDU, never an HDUList slice.
            hdu = _t.cast(_ImageHDU, hdul[self._ext])
            header = hdu.header.copy()
        logger.debug('reading file %s', file)
        rel_file = self.relative_path(file)
        hdr: dict[str, _t.Any] = {_files_col: rel_file}
        hdr.update(dict(header))

        # get rid of comments, history and empty keys
        hdr.pop('COMMENT', None)
        hdr.pop('HISTORY', None)
        hdr.pop('', None)

        self._table.add_rows(hdr, add_columns=True)

    def remove_file(self, file: _PathLike | int | np.integer) -> None:
        """Remove a file from the group's database index without deleting it
        from disk.

        Parameters
        ----------
        file
            File path or zero-based integer row index of the file in the group.

        Raises
        ------
        ValueError
            If a specified file path is not present in the group.
        TypeError
            If ``file`` is a boolean.
        """
        if isinstance(file, (bool, np.bool_)):
            raise TypeError('Boolean index is not supported in remove_file.')
        if isinstance(file, (int, np.integer)):
            index = int(file)
        else:
            rel_file = self.relative_path(file)
            if rel_file not in self._table[_files_col]:
                raise ValueError(f'{rel_file} file not in group')
            index = self._table.index_of({_files_col: rel_file})
        self._table.delete_row(index)

    def full_path(self, file: _PathLike | int | np.integer) -> str:
        """Get the full path of a file in the group.

        Parameters
        ----------
        file
            File path or zero-based integer index of the file.

        Returns
        -------
        path
            Full path of the file.
        """
        if isinstance(file, (bool, np.bool_)):
            raise TypeError('Boolean index is not supported in full_path.')
        if isinstance(file, (int, np.integer)):
            resolved = self._table[_files_col][int(file)]
        else:
            resolved = os.fspath(file)
        if self._db_dir is not None:
            return os.path.abspath(os.path.join(self._db_dir, resolved))
        return resolved

    def relative_path(self, file: _PathLike) -> str:
        """Get the relative path of a file.

        Parameters
        ----------
        file
            Full path of the file.

        Returns
        -------
        path
            Relative path of the file.
        """
        if self._db_dir is not None:
            return os.path.relpath(file, self._db_dir)
        return os.fspath(file)

    def __getitem__(self, item: str | int | np.integer | slice | _npt.ArrayLike) -> FitsFileGroup | list[_t.Any]:
        """Return a summary column or an independent group containing selected
        rows.

        A keyword name selects its column values. An integer selects a one-file
        group; slices and index arrays select a group in the requested order.
        Unsupported keys raise KeyError.
        """
        if isinstance(item, str):
            return self._table[item].values

        # returning FitsFileGroups
        if isinstance(item, (bool, np.bool_)):
            raise KeyError(f'{item}')
        if isinstance(item, (int, np.integer)):
            # single index will be interpreted as a single file group
            return self.__copy__(indexes=[int(item)])
        if isinstance(item, slice):
            item = list(range(*item.indices(len(self))))
        if isinstance(item, (np.ndarray, list)):
            arr = np.asarray(item)
            if arr.dtype == bool:
                if arr.ndim != 1 or len(arr) != len(self):
                    raise IndexError('Boolean mask must be 1D with the same length as the group.')
                arr = np.flatnonzero(arr)
            return self.__copy__(indexes=arr)

        raise KeyError(f'{item}')

    def __setitem__(self, item: str | tuple[str, int | np.integer], value: _t.Any) -> None:
        """Set the value of a keyword in the summary."""
        self._table[item] = value

    @_t.overload
    def _intern_yelder(self, ext: _Extension | None = None, *, ret_type: _t.Literal['header'],
                       **kwargs: _t.Any) -> _t.Iterator[fits.Header]: ...

    @_t.overload
    def _intern_yelder(self, ext: _Extension | None = None, *, ret_type: _t.Literal['data'],
                       **kwargs: _t.Any) -> _t.Iterator[_npt.NDArray | None]: ...

    @_t.overload
    def _intern_yelder(self, ext: _Extension | None = None, *, ret_type: _t.Literal['hdu'],
                       **kwargs: _t.Any) -> _t.Iterator[_ImageHDU]: ...

    @_t.overload
    def _intern_yelder(self, ext: _Extension | None = None, *, ret_type: _t.Literal['framedata'],
                       **kwargs: _t.Any) -> _t.Iterator[FrameData]: ...

    @_t.overload
    def _intern_yelder(self, ext: _Extension | None = None,
                       ret_type: _t.Literal['header', 'data', 'hdu', 'framedata'] | None = None,
                       **kwargs: _t.Any) -> _t.Iterator[fits.Header | _ImageHDU | _npt.NDArray | FrameData | None]: ...

    def _intern_yelder(self, ext: _Extension | None = None,
                       ret_type: _t.Literal['header', 'data', 'hdu', 'framedata'] | None = None,
                       **kwargs: _t.Any) -> _t.Iterator[fits.Header | _ImageHDU | _npt.NDArray | FrameData | None]:
        """Iterate over files."""
        if ret_type not in ('header', 'data', 'hdu', 'framedata'):
            raise ValueError(f'Invalid ret_type: {ret_type!r}')
        target_ext = ext if ext is not None else self._ext

        def _iterator() -> _t.Iterator[fits.Header | _ImageHDU | _npt.NDArray | FrameData | None]:
            for i in self.files:
                if ret_type == 'header':
                    with fits.open(i, **kwargs) as hdul:
                        hdu = _t.cast(_ImageHDU, hdul[target_ext])
                        header = hdu.header.copy()
                    yield header
                elif ret_type == 'data':
                    with fits.open(i, **kwargs) as hdul:
                        hdu = _t.cast(_ImageHDU, hdul[target_ext])
                        data = hdu.data
                        arr = None if data is None else np.array(data, copy=True)
                    yield arr
                elif ret_type == 'hdu':
                    with fits.open(i, **kwargs) as hdul:
                        hdu = _t.cast(_ImageHDU, hdul[target_ext]).copy()
                        if hdu.data is not None:
                            hdu.data = np.array(hdu.data, copy=True)
                    yield hdu
                elif ret_type == 'framedata':
                    yield check_framedata(i, hdu=target_ext, **kwargs)

        return _iterator()

    def hdus(self, ext: _Extension | None = None, **kwargs: _t.Any) -> _t.Iterator[_ImageHDU]:
        """Read the files and iterate over their FITS HDUs.

        Parameters
        ----------
        ext
            FITS extension to load. Defaults to the group's ``ext``.
        **kwargs
            Additional keyword arguments forwarded to `astropy.io.fits.open`.

        Yields
        ------
        hdu
            Target HDU from each indexed file.
        """
        return self._intern_yelder(ext=ext, ret_type='hdu', **kwargs)

    def headers(self, ext: _Extension | None = None, **kwargs: _t.Any) -> _t.Iterator[fits.Header]:
        """Read the files and iterate over their FITS headers.

        Parameters
        ----------
        ext
            FITS extension to load. Defaults to the group's ``ext``.
        **kwargs
            Additional keyword arguments forwarded to `astropy.io.fits.open`.

        Yields
        ------
        header
            Header of the selected extension from each indexed file.
        """
        return self._intern_yelder(ext=ext, ret_type='header', **kwargs)

    def data(self, ext: _Extension | None = None, **kwargs: _t.Any) -> _t.Iterator[_npt.NDArray | None]:
        """Read the files and iterate over their data arrays.

        Parameters
        ----------
        ext
            FITS extension to load. Defaults to the group's ``ext``.
        **kwargs
            Additional keyword arguments forwarded to `astropy.io.fits.open`.

        Yields
        ------
        data
            Data array of the selected extension from each indexed file.
        """
        return self._intern_yelder(ext=ext, ret_type='data', **kwargs)

    def framedata(self, ext: _Extension | None = None, **kwargs: _t.Any) -> _t.Iterator[FrameData]:
        """Read the files and iterate over their
        `~astropop.framedata.FrameData` objects.

        Parameters
        ----------
        ext
            FITS extension forwarded as ``hdu`` to
            `~astropop.framedata.check_framedata`. Defaults to the group's
            ``ext``. Note that the FITS reader currently selects the first HDU
            containing image data in multi-image files; iterate over ``hdus``
            and call ``read_framedata`` directly when selecting a later image
            extension.
        **kwargs
            Additional keyword arguments forwarded to
            `~astropop.framedata.check_framedata`.

        Yields
        ------
        frame
            Loaded `~astropop.framedata.FrameData` for each indexed file.
        """
        return self._intern_yelder(ext=ext, ret_type='framedata', **kwargs)
