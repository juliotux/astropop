.. include:: ../../references.txt

Fits File Collections
=====================

Observing runs often span hundreds of FITS images across multiple nights,
filters, exposure times, and calibration types. Loading every pixel array just
to group biases, flats, and science exposures wastes memory and disk I/O.
|FitsFileGroup| solves this by scanning only the selected FITS header
extension of each file and storing its metadata in an Astropy ``Table``.
An optional ECSV cache saves the table and scan settings for reuse.

From that lightweight index, |FitsFileGroup| lets you inspect headers as a
table via ``summary`` and column indexing (``group['FILTER']``), select subsets
with ``filtered()`` comparisons, split nights or configurations with
``group_by()``, add custom classification columns without modifying
the source FITS files, and lazily stream only the observations you need through
``headers()``, ``data()``, ``hdus()``, or ``framedata()`` iterators. For a
complete extension-selection and cache-reuse workflow, see
:doc:`../../tutorials/diagnostics/fits_collections`.

.. container:: fixed-width-diagram compact-flowchart

    .. mermaid::
        :align: center
        :alt: FITS paths lead to a selected-header scan, an Astropy Table, metadata selection, and on-demand pixel reads. Scanning and selecting operate on metadata; iteration opens only the selected observations.
        :caption: Index metadata first, select observations second, then read pixels on demand. Editing the index does not rewrite source FITS files.

        flowchart TB
            accTitle: FITS selection before pixel loading
            accDescr: Paths feed a header scan and header table. Metadata queries select rows before an iterator opens the selected observations. Source FITS files remain unchanged.
            paths["FITS paths"] --> scan["Read selected HDU headers"]
            scan --> db["Astropy header table"]
            db --> select["Select or group rows"]
            select --> read["Read selected observations<br/>only when iterated"]

The diagram separates two kinds of access:

.. list-table:: What is read at each stage
    :header-rows: 1
    :widths: 24 32 44

    * - Stage
      - Interface
      - Data accessed
    * - Inspect metadata
      - ``summary``, ``values``
      - Header values already held in the table; no image array is loaded.
    * - Select observations
      - ``filtered()``, ``group_by()``
      - Index rows identifying existing FITS files.
    * - Iterate over a selection
      - ``headers()``, ``data()``, ``hdus()``, ``framedata()``
      - The requested content of each selected file, opened on demand.

Editing a group updates only its header table, never the FITS files on disk.

Initializing a |FitsFileGroup|
------------------------------

Supply ``location`` to scan a directory recursively, or ``files`` for an explicit
list. The arguments are mutually exclusive. ``ext`` selects the header extension;
an empty primary HDU can require ``ext=1`` or an extension name.

.. code-block:: pycon

    >>> from pathlib import Path  # doctest: +SKIP
    >>> from astropop.file_collection import FitsFileGroup, list_fits_files  # doctest: +SKIP

    >>> folder = Path('/path/to/data').resolve()  # doctest: +SKIP

    >>> # Index the science extension rather than the empty primary HDU.
    >>> group = FitsFileGroup(location=folder, ext=1, cache_table='headers.ecsv')  # doctest: +SKIP

``cache_table=None`` keeps the collection only in memory. A file path enables
an ECSV cache, written after construction and subsequent mutations. An existing
cache is loaded without rereading FITS headers. Call
``group.update(location=folder)`` or construct with ``update=True`` to rebuild
after headers change. Rebuilding removes custom columns, so keep their
provenance separately. Filtered, sliced, grouped and copied collections have
independent tables and do not overwrite the original cache.

This replaces the former ``database`` argument and SQLite format. Existing
SQLite indexes must be rebuilt from the FITS files. ECSV stores column dtypes,
masks and scan settings in a readable text table; see the
`Astropy ECSV format documentation <https://docs.astropy.org/en/stable/io/ascii/ecsv.html>`_.

``compression=True`` includes recognized compressed FITS suffixes in directory
scans. ``fits_ext`` overrides the searched suffixes. ``glob_include`` and
``glob_exclude`` use shell-style patterns against the discovered path, including
its directory. For example, ``str(folder / 'BIAS*')`` matches paths beginning
with that absolute prefix; ``'BIAS*'`` alone does not match absolute paths.
To select basenames across subdirectories, build the list explicitly:

.. code-block:: pycon

    >>> bias_files = [name for name in list_fits_files(folder)
    ...               if Path(name).name.startswith('BIAS')]  # doctest: +SKIP
    >>> biases = FitsFileGroup(files=bias_files, ext=1)  # doctest: +SKIP

    >>> print('Selected bias files:', len(biases))  # doctest: +SKIP

Compressed primary headers
--------------------------

For ``ext=0`` (the default), collection scans read the primary header directly
from a decompressed stream and stop after its FITS header blocks. This avoids
seeking through the compressed pixel payload just to index metadata. Codec
buffers may still decompress some bytes beyond the header.

The reader detects compression from file contents and supports gzip, bzip2,
xz/lzma and single-member ZIP archives. Unix ``.Z`` compression is supported
when the installed Astropy provides its optional ``uncompresspy`` decoder.
Directory discovery with ``compression=True`` includes ``.gz``, ``.bz2``,
``.xz``, ``.zip`` and ``.Z`` suffixes; use ``files`` or ``fits_ext`` for other
filename conventions.

Other HDU selectors, including named extensions and tile-compressed image
extensions, use Astropy's FITS reader. Selecting an extension in an xz file
requires Astropy 7.1 or newer; primary-header scans also support xz on 7.0.
Reading later headers can still require decompressing preceding data in an
externally compressed file. The optimization applies to construction and
``update()``; ``headers()``, ``data()`` and ``hdus()`` retain their on-demand
FITS iteration behavior.

The direct reader uses :meth:`astropy.io.fits.Header.fromfile` with binary
streams. See Astropy's :func:`astropy.utils.data.get_readable_fileobj` for
compression detection and its optional decoder requirements.

Parallel header scanning
------------------------

``workers=1`` reads headers sequentially and is the default. Set ``workers``
to a larger positive integer to read different files concurrently in threads.
This can help with compressed FITS files, where decompression adds CPU work to
each read. Start with a small count, such as four; the useful count depends on
CPU capacity, storage throughput and network latency. The setting applies to
construction and ``update()``; iterators such as ``headers()`` continue to
open their yielded files on demand.

Each worker opens and closes its own FITS file. Successful rows retain input
order even when reads finish in a different order. Unreadable files are logged
and skipped, as in sequential scans. The table is assembled and the cache is
written once after the scan completes.

.. code-block:: pycon

    >>> # Parallelize the first scan and cache headers for later sessions.
    >>> group = FitsFileGroup(location=folder, fits_ext='.fts.bz2', workers=4,
    ...                       cache_table='headers.ecsv')  # doctest: +SKIP

    >>> # Override the worker count for this and subsequent updates.
    >>> group.update(workers=2)  # doctest: +SKIP

Copies and selections retain the parent's worker count. Worker counts are
execution settings and are not saved in ECSV: pass ``workers=4`` again when
reopening a cache if later updates should use four threads. Reopening an
unchanged cache reads the saved table without scanning the FITS files.

Files Summary and Header Keyword Values
---------------------------------------

``group.summary`` returns a Table copy, so modifying that copy does not update
the collection. Missing header keys are masked table entries and appear as
``None`` in ``values()`` and column indexing. ``filtered({'KEY': None})``
selects those missing measurements. Empty strings remain distinct from missing
values when saving and reopening a cache.

``group.files`` resolves stored paths relative to the cache file's directory.
Collections without a cache retain paths as supplied. A cache and its
observations can move together as long as their relative layout is preserved;
moving only the cache breaks those references.

.. code-block:: pycon

    >>> print('Indexed files:', len(group))  # doctest: +SKIP
    >>> print('Columns:', group.summary.colnames)  # doctest: +SKIP
    >>> print('Filters:', group.values('FILTER', unique=True))  # doctest: +SKIP

``values`` preserves file order unless ``unique=True`` is requested. Header
columns are normalized in the summary; inspect ``summary.colnames`` before
using names in operations that require exact spelling.

Inspect a small explicit group
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

For this example, ``example_folder`` contains ``image_0.fits`` through
``image_2.fits``. Each has an empty primary HDU and a ``SCI`` image extension
with a ``FILTER`` header. Listing paths first lets an application inspect or
modify the input list before constructing its group:

.. doctest::
    :hide:

    >>> from pathlib import Path
    >>> from tempfile import TemporaryDirectory
    >>> import numpy as np
    >>> from astropy.io import fits

    >>> _file_example = TemporaryDirectory()
    >>> example_folder = Path(_file_example.name).resolve()
    >>> for index, band in enumerate(('R', 'B', 'R')):
    ...     image = fits.ImageHDU(np.full((2, 3), index + 1.), name='SCI')
    ...     image.header['FILTER'] = band
    ...     image.header['BUNIT'] = 'adu'
    ...     fits.HDUList([fits.PrimaryHDU(), image]).writeto(example_folder / f'image_{index}.fits')

.. doctest::

    >>> from astropop.file_collection import FitsFileGroup, list_fits_files

    >>> paths = list_fits_files(example_folder)
    >>> small = FitsFileGroup(files=paths, ext='SCI', workers=2,
    ...                       cache_table=example_folder / 'example.ecsv')

    >>> print('Files:', [Path(name).name for name in small.files])
    Files: ['image_0.fits', 'image_1.fits', 'image_2.fits']
    >>> print('Filter column:', [key for key in small.keys if key == 'filter'])
    Filter column: ['filter']
    >>> print('Filter values:', small['filter'])
    Filter values: ['R', 'B', 'R']
    >>> print('First-file group:', len(small[0]), '; first-two group:', len(small[:2]))
    First-file group: 1 ; first-two group: 2

    >>> stored = small.relative_path(small.files[0])

    >>> print('Stored path:', stored)
    Stored path: image_0.fits
    >>> print('Resolved file:', Path(small.full_path(stored)).name)
    Resolved file: image_0.fits

Changes to a cached group are saved automatically. Reopening the cache
restores custom columns without reading the FITS headers again::

    >>> small.add_column('reviewed', [False] * len(small))
    >>> restored = FitsFileGroup(cache_table=example_folder / 'example.ecsv')

    >>> print('Saved review state:', restored.values('reviewed'))
    Saved review state: [False, False, False]

``keys`` lists indexed column names. String indexing selects a column using
its actual name (and ``group[col] = values`` adds or updates a column); integer
indexing returns a one-file group, and a slice returns a group with the
selected rows. These groups refer to the original observations; they do not
write new image files. ``relative_path`` and ``full_path`` translate between
cache-relative filenames and filesystem paths (``full_path`` also accepts an
integer row index). Collections without a cache have no cache directory, so there
is no relative-path conversion in that case.

Use :func:`~astropop.file_collection.list_fits_files` when only paths are
needed, without creating a metadata index. It searches recursively and returns
a sorted list, selecting ``.fits``, ``.fts``, ``.fit`` and ``.fz`` suffixes by
default. ``fits_extensions`` selects other suffixes, including compressed ones
such as ``'.fits.gz'``. ``glob_include`` and ``glob_exclude`` match discovered
paths as described above. Selection is by filename; it does not open files to
verify their FITS contents::

    >>> from astropop.file_collection import list_fits_files

    >>> discovered = list_fits_files(example_folder)
    >>> print('Discovered:', [Path(name).name for name in discovered])
    Discovered: ['image_0.fits', 'image_1.fits', 'image_2.fits']

The alternate iterators below read the selected ``SCI`` extension (which is
the first image HDU in these files) and return different objects. This example
retains only short summaries::

    >>> print('Header filters:', [header['FILTER'] for header in small.headers(ext='SCI')])
    Header filters: ['R', 'B', 'R']
    >>> print('Image means:', [float(np.mean(pixels)) for pixels in small.data(ext='SCI', memmap=False)])
    Image means: [1.0, 2.0, 3.0]
    >>> print('HDU names:', [hdu.name for hdu in small.hdus(ext='SCI', memmap=False)])
    HDU names: ['SCI', 'SCI', 'SCI']
    >>> print('Frame units:', [str(frame.unit) for frame in small.framedata(ext='SCI')])
    Frame units: ['adu', 'adu', 'adu']

Use ``headers`` when pixel data are unnecessary, ``data`` for array-only
processing, ``hdus`` for both header and data, and ``framedata`` when reduction
functions need units and optional arrays. These are read interfaces; changing
a yielded object does not automatically write the source FITS file.

The cache holds no open file handle between operations::

    >>> del small

.. doctest::
    :hide:

    >>> _file_example.cleanup()

Adding or Removing Files
------------------------

``add_file`` reads a file's header into the group. ``remove_file`` removes its
entry (by path or integer row index) from the index without deleting the
observation. Use resolved paths when updating a group to avoid ambiguity about
relative filenames.

.. code-block:: pycon

    >>> new_file = folder / 'new_exposure.fits'  # doctest: +SKIP
    >>> group.add_file(new_file)  # doctest: +SKIP

    >>> print('Indexed after addition:', len(group))  # doctest: +SKIP

    >>> group.remove_file(new_file)  # doctest: +SKIP

    >>> print('Indexed after removal:', len(group))  # doctest: +SKIP

Adding a Custom Column
----------------------

Store a per-file classification in the index with ``add_column``. Values must
correspond to the current file order. The column is not written to FITS headers.

.. code-block:: pycon

    >>> group.add_column('reviewed', [False] * len(group))  # doctest: +SKIP

    >>> print('Review state:', group.values('reviewed'))  # doctest: +SKIP

Filtering and Grouping Files
----------------------------

Filtering and grouping return new groups. They select references to the existing
observations; they do not copy or calibrate the underlying FITS data.

Filtering by Keyword Values
^^^^^^^^^^^^^^^^^^^^^^^^^^^

``filtered`` requires every supplied keyword/value criterion to match. Keyword
lookup here is case-insensitive. Check the selection count before combining it.

.. code-block:: pycon

    >>> # Select matching header values before opening the pixel arrays.
    >>> red_science = group.filtered({'FILTER': 'R', 'IMAGETYP': 'LIGHT'})  # doctest: +SKIP

    >>> print('R-band science exposures:', len(red_science))  # doctest: +SKIP

Grouping Files
^^^^^^^^^^^^^^

``group_by`` yields groups sharing the selected header values. Unlike filtering,
it requires exact summary-column names. ``values(keyword, unique=True)`` returns
unique values for that keyword (computed via ``set``, so order is not
guaranteed). For a lowercase ``filter`` column:

.. code-block:: pycon

    >>> for subset in group.group_by(['filter']):
    ...     print('Filter:', subset.values('FILTER', unique=True),
    ...           'frames:', len(subset))  # doctest: +SKIP

For calibration selection, group by detector, binning, readout mode and geometry
as well as filter where appropriate. Those keyword names are instrument-specific;
see :doc:`../../tutorials/ccd_reduction/policies` for an application-level policy.

Iterators
---------

The iterators load files on demand. Choose the data extension explicitly when
iterating, even if you indexed another extension's header:

.. code-block:: pycon

    >>> import numpy as np  # doctest: +SKIP

    >>> # Iterate over frames instead of keeping every image array in a list.
    >>> for frame in red_science.framedata(ext=1):
    ...     print('Shape:', frame.shape, 'median:', float(np.median(frame.data)))  # doctest: +SKIP

``headers`` yields headers, ``data`` yields image arrays, and ``hdus`` yields
image HDUs for the selected ``ext``. ``framedata`` delegates to
``check_framedata``, which currently reads the **first** HDU containing image
data rather than an arbitrary later extension in a multi-image FITS file; to
load a specific image extension from a multi-image file, iterate over
``group.hdus(ext=...)`` and pass each HDU to ``read_framedata``. Keep only
measurements or output paths when processing a large group: converting an
iterator to a list retains all its objects, and the last loop variable also
remains bound after iteration.

``use_memmap_backend=True`` on ``framedata`` moves its arrays into temporary
mapped files. ``cache_folder`` controls their location; this does not impose a
whole-process RAM limit. See :doc:`../utilities/cache` for cache ownership
and cleanup, and :ref:`imcombine-memory-planning` for combination storage.


Input and result diagnostics
----------------------------

.. list-table:: Symptoms, checks and recovery
    :header-rows: 1
    :widths: 24 40 36

    * - Symptom
      - Minimal diagnostic
      - Recovery and contract
    * - Grouping FITS files says a key column is missing
      - Inspect ``group.summary.colnames``.
      - Use exact case for ``group_by`` even if header filtering accepted
        uppercase names. See :doc:`../../tutorials/diagnostics/fits_collections`.


Reference/API
-------------

.. automodapi:: astropop.file_collection
    :no-inheritance-diagram:


.. currentmodule:: None

Related topics
--------------

.. toctree::
    :maxdepth: 1

    fits_utils
