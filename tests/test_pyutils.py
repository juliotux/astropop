# Licensed under a 3-clause BSD style license - see LICENSE.rst
# flake8: noqa: F403, F405

import pytest
import shlex
import sys
from astropop.py_utils import string_fix, batch_key_replace, \
                              run_command, check_number, \
                              broadcast
import numpy as np

from astropop.testing import *
from astropop.logger import logger, log_to_list


@pytest.mark.parametrize('v, exp', [(1, True),
                                    (1.5, True),
                                    ('2', False),
                                    ('2.5', False),
                                    (1+3j, False),
                                    (5j, False),
                                    ('A', False),
                                    ('AB', False),
                                    ([1, 2, 3], False),
                                    (np.array([1, 2]), False),
                                    (np.int16('3'), True),
                                    (np.float64(3), True),
                                    (False, False),
                                    ((1, 2, 3), False)])
def test_check_number(v, exp):
    if exp:
        assert_true(check_number(v))
    else:
        assert_false(check_number(v))


@pytest.mark.parametrize("inp, enc, res", [("a!^1ö~[😀", None, "a!^1ö~[😀"),
                                           ("a!^1ö~[😀", "utf-8", "a!^1ö~[😀"),
                                           ("a!1[", 'latin-1', "a!1["),
                                           (b'bytes', None, 'bytes'),
                                           (42, None, "42")])
def test_string_fix(inp, enc, res):
    if enc is not None:
        inp = inp.encode(enc)
        assert_equal(string_fix(inp, enc), res)
    else:
        assert_equal(string_fix(inp), res)


class Test_RunCommand():
    # Exercise list and string commands with the active interpreter. Bash may
    # be absent or resolve to an unconfigured WSL launcher on Windows.
    _stdout_args = [sys.executable, '-u', '-c',
                    'import time\nfor i in range(1, 11):\n'
                    '    print(i)\n    time.sleep(0.1)']
    _stderr_args = [sys.executable, '-c',
                    'import sys; print("this is an error", file=sys.stderr)']
    com = (_stdout_args, shlex.join(_stdout_args))
    com2 = (shlex.join(_stderr_args), _stderr_args)

    def test_run_command_preserves_arguments(self):
        import json

        # Windows executable paths cannot use POSIX single-quote escaping.
        # Arguments must also survive spaces, quotes and shell operators.
        values = ['two words', r'C:\path with spaces\file', '"quoted"',
                  'a&b|c;d', '%PATH%', '']
        # Emit Windows line endings explicitly on every test platform.
        script = ('import json, sys; sys.stdout.buffer.write('
                  '(json.dumps(sys.argv[1:]) + "\\r\\n").encode()); '
                  'sys.stderr.buffer.write(b"error line\\r\\n")')
        args = [sys.executable, '-c', script, *values]
        result, stdout, stderr = run_command(args)
        assert_equal(result.returncode, 0)
        assert_equal(result.args, args)
        assert_equal(stdout, [json.dumps(values)])
        assert_equal(stderr, ['error line'])

    # This test break all the others
    # def test_nested_async(self):
    #     import asyncio
    #     async def async_func():
    #         run_command(['ls', '/'])

    #     asyncio.run(async_func())

    def test_process_error(self):
        import subprocess
        with pytest.raises(subprocess.CalledProcessError):
            run_command(shlex.join([sys.executable, '-c',
                                    'import sys; sys.exit(1000)']))

    @pytest.mark.parametrize('com', com)
    def test_run_command(self, com):
        stdout = []
        stderr = []
        _, out, err = run_command(com, stdout=stdout, stderr=stderr,
                                  stdout_loglevel='WARN')
        assert_is(out, stdout)
        assert_is(err, stderr)
        assert_equal(stdout, [str(i) for i in range(1, 11)])
        assert_equal(stderr, [])

    @pytest.mark.parametrize('com', com2)
    def test_run_command_stderr(self, com):
        stdout = []
        stderr = []
        _, out, err = run_command(com, stdout=stdout, stderr=stderr,
                                  stdout_loglevel='WARN')
        assert_is(out, stdout)
        assert_is(err, stderr)
        assert_equal(stdout, [])
        assert_equal(stderr, ['this is an error'])

    @pytest.mark.parametrize('com', com)
    def test_logging(self, com, caplog):
        caplog.set_level('DEBUG', logger=logger.name)
        logl = []
        expect_log = []
        if not isinstance(com, list):
            com = shlex.split(com)
            # expect_log += ['Converting string using shlex']
        logcmd = com
        logcmd = " ".join(logcmd)
        expect_log += [f"Runing: {logcmd}"]
        expect_log += list(range(1, 11))
        expect_log += [f"Done with process: {logcmd}"]

        lh = log_to_list(logger, logl)
        stdout = []
        stderr = []
        _, out, err = run_command(com, stdout=stdout, stderr=stderr,
                                  stdout_loglevel='WARN')
        assert_is(out, stdout)
        assert_is(err, stderr)
        assert_equal(stdout, [str(i) for i in range(1, 11)])
        assert_equal(stderr, [])
        assert_equal(logl, expect_log)
        logger.removeHandler(lh)

    @pytest.mark.parametrize('com', com2)
    def test_logging_err(self, com, caplog):
        caplog.set_level('DEBUG', logger=logger.name)
        logl = []
        expect_log = []
        if not isinstance(com, list):
            com = shlex.split(com)
            # expect_log += ['Converting string using shlex']
        logcmd = com
        logcmd = " ".join(logcmd)
        expect_log += [f"Runing: {logcmd}"]
        expect_log += ['this is an error']
        expect_log += [f"Done with process: {logcmd}"]

        lh = log_to_list(logger, logl)
        stdout = []
        stderr = []
        _, out, err = run_command(com, stdout=stdout, stderr=stderr,
                                  stdout_loglevel='DEBUG',
                                  stderr_loglevel='ERROR')
        assert_is(out, stdout)
        assert_is(err, stderr)
        assert_equal(stdout, [])
        assert_equal(stderr, ['this is an error'])
        assert_equal(logl, expect_log)
        logger.removeHandler(lh)


class Test_BatchKeyReplace():
    def test_batch_key_replace(self):
        dic1 = {'a': '{b} value', 'b': '6{c}', 'c': 2}
        batch_key_replace(dic1)
        assert_equal(dic1['a'], '62 value')

    def test_batch_key_replace_list(self):
        dic1 = {'a': '{b} value', 'b': ['6{c}', '4{d}'], 'c': 1, 'd': 2}
        batch_key_replace(dic1)
        assert_equal(dic1['a'], "['61', '42'] value")


class Test_Broadcast():
    def test_broadcast(self):
        a = np.arange(10)
        b = np.arange(1, 11)
        c = 2

        bc = broadcast(a, b, c)
        iterator = iter(bc)

        indx = 0
        for i in range(10):
            assert_equal(next(iterator), [a[indx], b[indx], c])
            indx += 1

        with pytest.raises(StopIteration):
            next(iterator)

    def test_broadcast_empty(self):
        with pytest.raises(ValueError):
            broadcast()

    def test_broadcast_wrong_shape(self):
        a = np.arange(10)
        b = np.arange(5)

        with pytest.raises(ValueError):
            broadcast(a, b)

    def test_broadcast_only_scalars(self):
        a = 1
        b = 2
        c = 3

        bc = broadcast(a, b, c)

        for i in bc:
            assert_equal(i, [a, b, c])

    def test_broadcast_superpass_32_limit(self):
        arr = [np.arange(10)]*64
        bc = broadcast(*arr)
        assert_equal(len(bc), 10)
        it = iter(bc)

        for i in range(10):
            assert_equal(next(it), [i]*64)

    def test_broadcast_iters_only_scalars(self):
        bc = broadcast(1, 2, 3)
        assert_equal(bc.iters, [[1], [2], [3]])

    def test_broadcast_iters(self):
        bc = broadcast(np.arange(10), 3, 2)

        assert_equal(bc.iters, [np.arange(10), [3]*10, [2]*10])

    def test_broadcast_with_None(self):
        bc = broadcast(np.arange(10), None, 2)

        assert_equal(bc.iters, [np.arange(10), [None]*10, [2]*10])



@pytest.mark.parametrize('loop_state', ['absent', 'idle', 'closed'])
def test_run_command_without_running_event_loop(loop_state):
    import asyncio
    import sys

    try:
        previous = asyncio.get_event_loop()
    except RuntimeError:
        previous = None
    loop = None if loop_state == 'absent' else asyncio.new_event_loop()
    if loop_state == 'closed':
        loop.close()
    asyncio.set_event_loop(loop)
    try:
        result, stdout, stderr = run_command([sys.executable, '-c', 'print(42)'])
        assert_equal(result.returncode, 0)
        assert_equal(stdout, ['42'])
        assert_equal(stderr, [])
        if loop_state == 'idle':
            assert not loop.is_closed()
    finally:
        if loop is not None:
            loop.close()
        asyncio.set_event_loop(previous)


def test_scalar_iterator_indexing():
    from astropop.py_utils import _scalar_iterator

    it = _scalar_iterator(42, 3)
    assert_equal(it[0], 42)
    assert_equal(it[2], 42)
    with pytest.raises(IndexError):
        _ = it[-1]
    with pytest.raises(IndexError):
        _ = it[3]


def test_subprocess_win32_branch(monkeypatch):
    import asyncio
    import sys
    from astropop.py_utils import _subprocess

    recorded = {}

    class FakeStream:
        def __init__(self, lines):
            self._lines = list(lines)

        async def readline(self):
            return self._lines.pop(0) if self._lines else b''

    class FakeProc:
        stdout = FakeStream([b'hello\n'])
        stderr = FakeStream([])

        async def wait(self):
            return 0

    async def fake_exec(*cmd, **kwargs):
        recorded['cmd'] = cmd
        return FakeProc()

    monkeypatch.setattr(sys, 'platform', 'win32')
    monkeypatch.setattr(asyncio, 'create_subprocess_exec', fake_exec)

    stdout, stderr = [], []
    res = asyncio.run(_subprocess(['echo', 'hi'], stdout, stderr, 20, 40,
                                  logger))
    assert_equal(recorded['cmd'], ('echo', 'hi'))
    assert_equal(stdout, ['hello'])
    assert_equal(res.returncode, 0)


def test_run_async_task_nested_loop_and_missing_nest_asyncio(monkeypatch):
    import asyncio
    import sys
    from astropop.py_utils import _run_async_task

    async def value():
        return 99

    async def run_inside_loop():
        return _run_async_task(value())

    assert_equal(asyncio.run(run_inside_loop()), 99)

    monkeypatch.setitem(sys.modules, 'nest_asyncio', None)

    async def run_without_nest():
        coro = value()
        try:
            return _run_async_task(coro)
        finally:
            coro.close()

    with pytest.raises(ImportError, match='nest-asyncio'):
        asyncio.run(run_without_nest())
