# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""Small python addons to be used in astropop."""

from __future__ import annotations

import typing as _t
import logging as _logging


from os import linesep
import re
import subprocess
import asyncio
import shlex
from numbers import Number

import numpy as np

from .logger import logger, resolve_level_string

_T = _t.TypeVar('_T')

__all__ = ['string_fix', 'batch_key_replace', 'check_number',
           'broadcast', 'run_command']


def string_fix(string: object, encode: str='utf-8') -> str:
    """Convert bytes or arbitrary objects into a Python `str`.

    Decodes `bytes` using ``encode`` and converts other non-`str` objects with
    `str`.

    Parameters
    ----------
    string
        Value to convert or decode into a string.
    encode
        Character encoding used when ``string`` is `bytes`.
        Default: ``'utf-8'``

    Returns
    -------
    string
        Converted Python string.

    Examples
    --------
    >>> from astropop.py_utils import string_fix
    >>> print(string_fix(b'object name'))
    object name
    >>> print(string_fix(42))
    42
    """
    if isinstance(string, bytes):
        string = string.decode(encode)
    elif not isinstance(string, str):
        # everything is not bytes or string
        string = str(string)

    return string


def check_number(value: object) -> bool:
    """Check if a value passed is a scalar number.

    Parameters
    ----------
    value
        Value to be checked.

    Returns
    -------
    is_number
        True for a ``numbers.Number`` instance other than ``bool`` or complex
        scalar types (including NumPy complex scalars such as
        ``np.complex64``), and False otherwise. It checks numeric scalar type
        only and does not test finiteness.

    Examples
    --------
    >>> from astropop.py_utils import check_number

    >>> # Boolean values and sequences do not count as scalar numbers here.
    >>> print(check_number(1.5), check_number(True), check_number([1.5]))
    True False False
    """
    if isinstance(value, Number):
        if not isinstance(value, (bool, complex, np.bool_, np.complexfloating)):
            return True
    return False


class _scalar_iterator(_t.Generic[_T]):
    """Iterator for scalar values."""
    def __init__(self, value: _T, length: int) -> None:
        """Retain a scalar and the number of times it should be exposed."""
        self.value = value
        self.length = length

    def __iter__(self) -> _t.Iterator[_T]:
        """Yield the same scalar the configured number of times."""
        for i in range(self.length):
            yield self.value

    def __getitem__(self, index: int) -> _T:
        """Return the scalar for a valid nonnegative index, otherwise raise IndexError."""
        if index >= self.length or index < 0:
            raise IndexError
        return self.value

    def __len__(self) -> int:
        """Return the configured repetition count."""
        return self.length


class broadcast:
    """Broadcast scalar and 1D sequence values to a common length.

    Parameters
    ----------
    *args
        Scalars (including `None`) and 1D sequences to broadcast together.
        All non-scalar arguments must have the same length.

    Raises
    ------
    ValueError
        If no arguments are provided or if sequence arguments have different
        lengths.

    Examples
    --------
    >>> from astropop.py_utils import broadcast

    >>> # Repeat scalar values while advancing through the coordinate list.
    >>> print(list(broadcast([1, 2, 3], 5, None)))
    [(1, 5, None), (2, 5, None), (3, 5, None)]
    """

    def __init__(self, *args: object) -> None:
        """Initialize the broadcast object."""
        if len(args) == 0:
            raise ValueError("Empty broadcast")

        lengths = [self._get_length(a) for a in args]
        seq_lengths = [i for i in lengths if i >= 0]
        if not seq_lengths:
            self.length = 1
        else:
            if len(set(seq_lengths)) > 1:
                raise ValueError("All array arguments must have the same "
                                 "length.")
            self.length = int(seq_lengths[0])
        self.args = [a if lengths[i] >= 0 else _scalar_iterator(a, self.length)
                     for i, a in enumerate(args)]

    def __iter__(self) -> _t.Iterator[tuple[object, ...]]:
        """Return the iterator."""
        for i in zip(*self.iters):
            yield i

    @staticmethod
    def _get_length(value: object) -> int:
        """Get the length of iterable only values."""
        if value is None or np.isscalar(value):
            return -1
        if getattr(value, 'ndim', None) == 0:
            return -1
        return int(len(value))

    @property
    def iters(self) -> list[_t.Iterable[object]]:
        """Return the list containing the iterators."""
        return self.args

    def __len__(self) -> int:
        """Return the length of the broadcast."""
        return self.length


def batch_key_replace(
    dictionary: _t.MutableMapping[str, _t.Any],
    key: str | None=None,
) -> None:
    """Replace ``{key}`` placeholders in dictionary string values recursively.

    Notes
    -----
    All replacements are performed in place; nothing is returned.

    Parameters
    ----------
    dictionary
        Dictionary whose string or list-of-string values contain ``{key}``
        placeholders.
    key
        Specific dictionary key to resolve. If `None`, all keys in
        ``dictionary`` are resolved.

    Raises
    ------
    ValueError
        If cyclic placeholder references are detected.

    Examples
    --------
    >>> from astropop.py_utils import batch_key_replace
    >>> settings = {'root': '/data', 'file': '{root}/image.fits'}

    >>> # Resolve references in place, preserving unrelated dictionary entries.
    >>> batch_key_replace(settings)
    >>> print(settings['file'])
    /data/image.fits
    """
    def _resolve_string(text: str, owner_key: str, visiting: set[str]) -> str:
        referenced = [i for i in dictionary.keys() if f'{{{i}}}' in text]
        if not referenced:
            return text
        for i in referenced:
            logger.debug("replacing key %s in key %s", i, owner_key)
            _resolve(i, visiting)
        ordered = sorted(referenced, key=lambda x: len(str(x)), reverse=True)
        pattern = re.compile('|'.join(re.escape(f'{{{i}}}') for i in ordered))
        replacements = {f'{{{i}}}': str(dictionary[i]) for i in ordered}
        return pattern.sub(lambda m: replacements[m.group(0)], text)

    def _resolve_list(
        items: list[_t.Any],
        owner_key: str,
        visiting: set[str],
    ) -> None:
        for idx, elem in enumerate(items):
            if isinstance(elem, str):
                items[idx] = _resolve_string(elem, owner_key, visiting)
            elif isinstance(elem, list):
                _resolve_list(elem, owner_key, visiting)

    def _resolve(k: str, visiting: set[str]) -> None:
        if k in visiting:
            raise ValueError(f"Cyclic key reference detected involving '{k}'.")
        val = dictionary[k]
        if not isinstance(val, (str, list)):
            return
        visiting.add(k)
        try:
            if isinstance(val, str):
                dictionary[k] = _resolve_string(val, k, visiting)
            else:
                _resolve_list(val, k, visiting)
        finally:
            visiting.remove(k)

    if key is None:
        for i in list(dictionary.keys()):
            _resolve(i, set())
    else:
        _resolve(key, set())


async def _read_stream(
    stream: asyncio.StreamReader,
    callback: _t.Callable[[bytes], object],
) -> None:
    """Read stream buffers."""
    while (line := await stream.readline()):
        callback(line)


async def _subprocess(
    args: _t.Sequence[str],
    stdout: list[str],
    stderr: list[str],
    stdout_loglevel: int,
    stderr_loglevel: int,
    logger: _logging.Logger,
    **kwargs: _t.Any,
) -> subprocess.CompletedProcess[str]:
    """Execute subprocesses."""
    def proccess_out(line: bytes, std_l: list[str], loglevel: int) -> None:
        """Decode a UTF-8 output line, remove its line ending, store it and log it."""
        decoded = line.decode("utf-8", errors="replace").rstrip('\r\n')
        std_l.append(decoded)
        logger.log(loglevel, decoded)

    if not args:
        raise ValueError('Command arguments cannot be empty.')

    proc = await asyncio.create_subprocess_exec(
        *args,
        limit=2**23,  # 8 MB
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        **kwargs)

    tasks = []
    loop = asyncio.get_running_loop()
    if proc.stdout:
        t = loop.create_task(_read_stream(proc.stdout,
                                          lambda x:
                                          proccess_out(x, stdout,
                                                       stdout_loglevel)))
        tasks.append(t)
    if proc.stderr:
        t = loop.create_task(_read_stream(proc.stderr,
                                          lambda x:
                                          proccess_out(x, stderr,
                                                       stderr_loglevel)))
        tasks.append(t)
    try:
        if tasks:
            await asyncio.gather(*tasks)
    except Exception:
        if getattr(proc, 'returncode', 0) is None:
            proc.kill()
        await proc.wait()
        raise

    returncode = await proc.wait()
    out_str = (linesep.join(stdout) + linesep) if stdout else ''
    err_str = (linesep.join(stderr) + linesep) if stderr else ''
    return subprocess.CompletedProcess(args=args,
                                       returncode=returncode,
                                       stdout=out_str,
                                       stderr=err_str)


def _run_async_task(task: _t.Coroutine[object, object, _T]) -> _T:
    """Run async task and avoid problems with Jupyter."""
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(task)

    # patch asyncio when running inside Jupyter or other running loop
    if loop and loop.is_running():
        try:
            import nest_asyncio
        except ImportError:
            task.close()
            raise ImportError('To run this command inside a running async '
                              'loop, like Jupyter Notebook, you need to '
                              'install `nest-asyncio` package. ')
        nest_asyncio.apply()

    fut = asyncio.ensure_future(task)
    return loop.run_until_complete(fut)


def run_command(
    args: str | bytes | _t.Sequence[str | bytes],
    stdout: list[str] | None=None,
    stderr: list[str] | None=None,
    stdout_loglevel: str | int='DEBUG',
    stderr_loglevel: str | int='ERROR',
    logger: _logging.Logger=logger,
    **kwargs: _t.Any,
) -> tuple[subprocess.CompletedProcess[str], list[str], list[str]]:
    """Run a command in command line with logging.

    Parameters
    ----------
    args
        Full command, with arguments, to be executed.
    stdout
        List to store the stdout of the command. If None, a new list will be
        created.
    stderr
        List to store the stderr of the command. If None, a new list will be
        created.
    stdout_loglevel
        Log level to print the stdout lines. Default is 'DEBUG'.
    stderr_loglevel
        Log level to print the stderr lines. Default is 'ERROR'.
    logger
        Custom logger to print the outputs.
    **kwargs
        Additional arguments passed to `~asyncio.create_subprocess_exec`.

    Returns
    -------
    process
        `~subprocess.CompletedProcess` result of the execution.
    stdout
        List of decoded stdout lines (without line endings).
    stderr
        List of decoded stderr lines (without line endings).

    Raises
    ------
    subprocess.CalledProcessError
        If the process exits with a non-zero return code.

    Examples
    --------
    >>> import sys
    >>> from astropop.py_utils import run_command

    >>> # Use this interpreter and an argument list instead of platform shell syntax.
    >>> completed, stdout, stderr = run_command([sys.executable, '-c', 'print(42)'])
    >>> print(completed.returncode, stdout, stderr)
    0 ['42'] []
    """
    # Put the cmd in python list, required
    if isinstance(args, (str, bytes)):
        logger.debug('Converting string using shlex')
        cmd_args = shlex.split(string_fix(args))
    else:
        cmd_args = [string_fix(a) if isinstance(a, bytes) else a for a in args]

    stdout_loglevel = resolve_level_string(stdout_loglevel)
    stderr_loglevel = resolve_level_string(stderr_loglevel)
    if stdout is None:
        stdout = []
    if stderr is None:
        stderr = []

    logger.info('Runing: %s', " ".join(cmd_args))
    # Run the command
    loc_logger = logger
    proc = _subprocess(cmd_args, stdout, stderr, stdout_loglevel,
                       stderr_loglevel, logger=loc_logger, **kwargs)

    result = _run_async_task(proc)
    # restore original args to mimic subproces.run()
    result.args = cmd_args
    if result.returncode != 0:
        raise subprocess.CalledProcessError(result.returncode, cmd_args,
                                            output=result.stdout,
                                            stderr=result.stderr)
    logger.info("Done with process: %s", " ".join(cmd_args))

    return result, stdout, stderr
