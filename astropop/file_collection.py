"""Module to manage and classify fits files."""

from __future__ import annotations

import fnmatch
import os
import typing as _t
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from io import BufferedIOBase
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import numpy.typing as _npt
from astropy.io import fits
from astropy.table import Column, MaskedColumn, Table, vstack
from astropy.utils.data import get_readable_fileobj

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
        return (patterns, )
    return tuple(patterns)


def _matches_file_patterns(filepath: str, includes: tuple[str, ...] | None, excludes: tuple[str, ...] | None) -> bool:
    """Apply inclusion and exclusion patterns to a full discovered path."""
    # Include patterns combine with OR; any exclusion vetoes the path.
    # None means no inclusion filter, whereas an empty tuple includes nothing.
    if includes is not None and not any(fnmatch.fnmatch(filepath, pat) for pat in includes):
        return False
    if excludes is not None and any(fnmatch.fnmatch(filepath, pat) for pat in excludes):
        return False
    return True


_metadata = 'astropop_collection'
_files_col = '__file'


def _normalize_str_or_list(value: str | _t.Iterable[str] | None) -> str | list[str] | None:
    """Preserve None or str; materialize other iterables as a list."""
    if value is None or isinstance(value, str):
        return value
    return list(value)


def _validate_workers(workers: int | np.integer) -> int:
    """Require a positive integer count without accepting Boolean values."""
    if isinstance(workers, (bool, np.bool_)) or not isinstance(workers, (int, np.integer)):
        raise TypeError('workers must be a positive integer.')
    if workers < 1:
        raise ValueError('workers must be a positive integer.')
    return int(workers)


@contextmanager
def _open_header_stream(file: _PathLike) -> _t.Iterator[_t.IO[bytes] | BufferedIOBase]:
    """Open decompressed bytes without seeking past an image's pixel data."""
    with open(file, 'rb') as raw:
        signature = raw.read(4)
        raw.seek(0)
        if signature.startswith(b'BZh'):
            import bz2

            # The Astropy bzip2 opener copies compressed input to a temporary
            # file. BZ2File can stream directly from our existing file handle.
            with bz2.BZ2File(raw, 'rb') as stream:
                yield stream
        elif signature.startswith(b'PK'):
            # Stream the sole ZIP member rather than extracting the image.
            # Multiple-member archives are also rejected by fits.open.
            with ZipFile(raw) as archive:
                names = archive.namelist()
                if len(names) != 1:
                    raise OSError('Zip archives must contain exactly one member.')
                with archive.open(names[0]) as stream:
                    yield stream
        else:
            # Astropy detects plain, gzip, xz/lzma and optional Unix .Z data
            # from magic bytes, so filenames need not carry a codec suffix.
            # Explicitly close codec wrappers too: for caller-owned files,
            # Astropy can leave gzip/xz wrappers to garbage collection.
            with get_readable_fileobj(raw, encoding='binary') as stream, closing(stream):
                yield stream


def _read_primary_header(file: _PathLike) -> fits.Header | None:
    """Read only the primary header, deferring unusual inputs to fits.open."""
    try:
        with _open_header_stream(file) as stream:
            header = fits.Header.fromfile(stream)
        if header and next(iter(header)) == 'SIMPLE':
            return header
    except (OSError, ValueError, UnicodeError):
        # Keep the existing reader's handling of malformed or unusual FITS.
        pass
    return None


class FitsFileGroup():
    """Manage and filter groups of FITS files by header keywords.

    Parameters
    ----------
    location
        Directory to scan recursively. Mutually exclusive with ``files``.
    files
        Explicit file list. Mutually exclusive with ``location``. With neither
        supplied, load ``cache_table`` if present, or create an empty group.
    ext
        FITS extension to be used. Default is 0.
    compression
        If True, add compression file name extensions to the list of
        extensions to be searched. Default is False.
    cache_table
        Optional path to an ECSV table containing the collection's header
        values and scan settings. An existing cache is loaded without reading
        FITS headers. New collections and later mutations save to this file.
        Default is `None`, which keeps the collection only in memory.
        Selections and copies have independent tables and do not write this
        cache.
    workers
        Maximum number of threads reading FITS headers concurrently during
        construction and ``update()``.
        ``1`` (default) reads sequentially. Larger values can speed up scans
        of compressed files. Input file order is preserved, and unreadable
        files are logged and skipped. The cache is saved after the scan.
        This execution setting is not stored in the cached table.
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
        If True, rebuild an existing cached table from the FITS headers upon
        initialization. Default is False.

    Raises
    ------
    ValueError
        If both ``location`` and ``files`` are specified, or if an unknown
        keyword argument is passed, or if ``workers`` is less than one.
    TypeError
        If ``workers`` is not an integer or is a Boolean.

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
                 ext: _Extension = 0, compression: bool = False, cache_table: _PathLike | None = None,
                 workers: int | np.integer = 1, **kwargs: _t.Any) -> None:
        """Load a cached table or build a collection from FITS headers."""
        self._ext = ext
        self._workers = _validate_workers(workers)
        self._extensions = _normalize_str_or_list(kwargs.pop('fits_ext', None))
        self._include = _normalize_str_or_list(kwargs.pop('glob_include', None))
        self._exclude = _normalize_str_or_list(kwargs.pop('glob_exclude', None))
        self._progress = bool(kwargs.pop('show_progress_bar', False))
        update = bool(kwargs.pop('update', False))

        for i in kwargs.keys():
            raise ValueError('Unknown parameter: {}'.format(i))

        if files is not None and location is not None:
            raise ValueError('You can only specify either files or location.')
        self._cache_table = None if cache_table is None else Path(cache_table).resolve()
        self._cache_dir = None if self._cache_table is None else self._cache_table.parent
        self._location = None if location is None else os.fspath(location)
        self._compression = bool(compression)
        self._table: Table = Table(names=[_files_col], dtype=['U1'], masked=True)
        if self._cache_table is not None and self._cache_table.exists():
            self._read_cache()
            if not update:
                return
        self.update(files, location, True if compression else None)

    def _list_files(self, files: _t.Sequence[_PathLike] | None, location: _PathLike | None,
                    compression: bool) -> _t.Sequence[_PathLike]:
        """Resolve explicit files or scan a directory using the configured
        filters.

        Files and location are mutually exclusive. With neither supplied,
        return an empty list. Compression controls the default extensions
        used for scanning.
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

    def _read_cache(self) -> None:
        """Read the ECSV summary and restore its scan configuration."""
        table = Table.read(self._cache_table, format='ascii.ecsv')
        if _files_col not in table.colnames:
            raise ValueError(f'Cached table must contain a {_files_col!r} column.')
        metadata = table.meta.get(_metadata, {})
        self._table = table
        self._include = metadata.get('glob_include', self._include)
        self._exclude = metadata.get('glob_exclude', self._exclude)
        self._extensions = metadata.get('fits_ext', self._extensions)
        ext = metadata.get('ext', self._ext)
        self._ext = tuple(ext) if isinstance(ext, list) else ext
        location = metadata.get('location')
        if location is not None:
            self._location = self.full_path(location)
        self._compression = metadata.get('compression', self._compression)

    def _write_cache(self) -> None:
        """Persist current headers and settings when a cache path is set."""
        if self._cache_table is None:
            return
        metadata = dict(self._table.meta or {})
        metadata[_metadata] = {
            'glob_include': self._include, 'glob_exclude': self._exclude, 'fits_ext': self._extensions,
            'ext': self._ext, 'location': None if self._location is None else self.relative_path(self._location),
            'compression': self._compression
        }
        self._table.meta = metadata
        # Separate mask columns distinguish missing values from empty strings.
        self._table.write(self._cache_table, format='ascii.ecsv', overwrite=True, serialize_method='data_mask')

    @property
    def files(self) -> list[str]:
        """List files in the group."""
        return [self.full_path(i) for i in self.values(_files_col)]

    @property
    def summary(self) -> Table:
        """Return an independent copy of the FITS header summary table."""
        return self._table.copy(copy_data=True)

    @property
    def keys(self) -> list[str]:
        """List the keywords of the headers table."""
        return list(self._table.colnames)

    def __copy__(self, indexes: _t.Sequence[int] | _npt.NDArray | None = None) -> FitsFileGroup:
        """Copy the current instance to a new object."""
        nfg = object.__new__(FitsFileGroup)
        nfg.__dict__ = self.__dict__.copy()
        selected = self._table if indexes is None else _t.cast(Table, self._table[list(indexes)])
        nfg._table = selected.copy(copy_data=True)
        # Selections own their table but retain the original path base.
        nfg._cache_table = None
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
        selected = np.ones(len(self), dtype=bool)
        for keyword, value in keywords.items():
            column = self._table.columns[keyword.casefold()]
            missing = np.ma.getmaskarray(column)
            if value is None:
                selected &= missing | np.array([v is None for v in column])
            else:
                selected &= np.asarray(np.ma.filled(column == value, False), dtype=bool)
        return self.__copy__(np.flatnonzero(selected))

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
               compression: bool | None = None, workers: int | np.integer | None = None) -> None:
        """Rebuild the header table and save the cache.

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
        workers
            Optional positive integer overriding the thread count for this
            scan and subsequent updates. ``None`` keeps the current setting.

        Raises
        ------
        ValueError
            If both ``files`` and ``location`` are supplied, or ``workers``
            is less than one.
        TypeError
            If ``workers`` is not an integer or is a Boolean.
        """
        worker_count = self._workers if workers is None else _validate_workers(workers)
        if files is None and location is None:
            if self._location is None:
                files = self.files or None
            else:
                location = self._location
        if compression is None:
            compression = self._compression
        resolved_files = self._list_files(files, location, compression)
        headers = self._iter_headers(resolved_files, worker_count)
        if self._progress:
            from tqdm import tqdm
            headers = tqdm(headers, total=len(resolved_files))
        rows = [row for row in headers if row is not None]
        # Construct all columns together to promote dtypes across the scan.
        # Missing header keys become masked entries, not placeholder values.
        self._table = Table(rows=rows, masked=True) if rows else Table(names=[_files_col], dtype=['U1'], masked=True)
        self._location = None if location is None else os.fspath(location)
        self._compression = bool(compression)
        self._workers = worker_count
        self._write_cache()

    def _iter_headers(self, files: _t.Sequence[_PathLike], workers: int) -> _t.Iterator[dict[str, object] | None]:
        """Read independent files while yielding results in input order."""
        if workers == 1:
            yield from map(self._read_header_safe, files)
        else:
            # Each task owns its FITS handle. Only the caller builds the table
            # and writes the cache after every worker has finished.
            with ThreadPoolExecutor(max_workers=workers) as pool:
                yield from pool.map(self._read_header_safe, files)

    def _read_header_safe(self, file: _PathLike) -> dict[str, object] | None:
        """Log unreadable files and keep the rest of a header scan usable."""
        try:
            return self._read_header(file)
        except Exception as error:
            logger.error('Error reading file %s: %s', file, error)
            return None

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
        vals = _t.cast(Column, self._table.columns[keyword.casefold()]).tolist()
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
        name = name.casefold()
        if name in self._table.colnames:
            raise ValueError(f'Column {name!r} already exists.')
        if values is None:
            self._table.add_column(MaskedColumn(name=name, length=len(self), mask=True))
        else:
            self[name] = values
            return
        self._write_cache()

    def add_file(self, file: _PathLike) -> None:
        """Add a FITS file to the group and index its header.

        Parameters
        ----------
        file
            Path to the FITS file. With a cache table, the path is
            stored relative to the cache file's directory.
        """
        row = Table(rows=[self._read_header(file)], masked=True)
        self._table = vstack([self._table, row], join_type='outer')
        self._write_cache()

    def _read_header(self, file: _PathLike) -> dict[str, object]:
        """Read one FITS header, retaining order and case-insensitive keys."""
        # HDU.readfrom seeks to the end of its data even for header access;
        # compressed streams must decompress those bytes to satisfy the seek.
        # Read primary headers directly and retain Astropy's extension lookup.
        header = _read_primary_header(file) if self._ext == 0 else None
        if header is None:
            with fits.open(file) as hdul:
                hdu = _t.cast(_ImageHDU, hdul[self._ext])
                header = hdu.header.copy()
        logger.debug('reading file %s', file)
        row: dict[str, object] = {_files_col: self.relative_path(file)}
        row.update((key.casefold(), value) for key, value in header.items() if key not in ('COMMENT', 'HISTORY', ''))
        return row

    def remove_file(self, file: _PathLike | int | np.integer) -> None:
        """Remove a file from the group's table without deleting it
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
            if rel_file not in self.values(_files_col):
                raise ValueError(f'{rel_file} file not in group')
            index = self.values(_files_col).index(rel_file)
        self._table.remove_row(index)
        self._write_cache()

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
            resolved = self.values(_files_col)[int(file)]
        else:
            resolved = os.fspath(file)
        if self._cache_dir is not None:
            return os.path.abspath(os.path.join(self._cache_dir, resolved))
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
        if self._cache_dir is not None:
            return os.path.relpath(file, self._cache_dir)
        return os.fspath(file)

    def __getitem__(self, item: str | int | np.integer | slice | _npt.ArrayLike) -> FitsFileGroup | list[_t.Any]:
        """Return a summary column or an independent group containing selected
        rows.

        A keyword name selects its column values. An integer selects a one-file
        group; slices and index arrays select a group in the requested order.
        Unsupported keys raise KeyError.
        """
        if isinstance(item, str):
            return self.values(item)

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
        if isinstance(item, tuple):
            name, index = item
            if isinstance(index, (bool, np.bool_)):
                raise KeyError(f'{item}')
            values = self.values(name)
            values[index] = value
            self[name] = values
            return
        name = item.casefold()
        if len(value) != len(self):
            raise ValueError('values must have the same length as the collection.')
        # Replacing the column lets Astropy widen strings and promote dtypes.
        self._table[name] = value
        self._write_cache()

    if _t.TYPE_CHECKING:
        # Return-type overloads are static contracts for the iterator modes.
        @_t.overload
        def _intern_yelder(self, ext: _Extension | None = None, *, ret_type: _t.Literal['header'],
                           **kwargs: _t.Any) -> _t.Iterator[fits.Header]:
            ...

        @_t.overload
        def _intern_yelder(self, ext: _Extension | None = None, *, ret_type: _t.Literal['data'],
                           **kwargs: _t.Any) -> _t.Iterator[_npt.NDArray | None]:
            ...

        @_t.overload
        def _intern_yelder(self, ext: _Extension | None = None, *, ret_type: _t.Literal['hdu'],
                           **kwargs: _t.Any) -> _t.Iterator[_ImageHDU]:
            ...

        @_t.overload
        def _intern_yelder(self, ext: _Extension | None = None, *, ret_type: _t.Literal['framedata'],
                           **kwargs: _t.Any) -> _t.Iterator[FrameData]:
            ...

        @_t.overload
        def _intern_yelder(self, ext: _Extension | None = None,
                           ret_type: _t.Literal['header', 'data', 'hdu', 'framedata'] | None = None,
                           **kwargs: _t.Any) -> _t.Iterator[fits.Header | _ImageHDU | _npt.NDArray | FrameData | None]:
            ...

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
                else:
                    # Validation above leaves only the framedata mode.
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
