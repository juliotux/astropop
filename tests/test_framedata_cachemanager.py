# Licensed under a 3-clause BSD style license - see LICENSE.rst
# flake8: noqa: F403, F405

import os
import subprocess
import sys
from pathlib import Path
import pytest
from astropop.framedata import cache_manager
from astropop.framedata.cache_manager import TempDir, BaseTempDir, TempFile

from astropop.testing import *


class Test_AtExit:
    @pytest.mark.parametrize('retain', [False, True])
    def test_process_exit(self, tmp_path, retain):
        # Run real interpreter shutdown in a child. Calling _run_exitfuncs in
        # pytest would also shut down coverage and unrelated library handlers.
        script = """
import sys
from astropop.framedata import cache_manager
from astropop.framedata.cache_manager import TempDir
cache_manager.DELETE_ON_EXIT = sys.argv[1] != 'retain'
folder = TempDir('testing')
print(folder.full_path)
with folder.create_file('owned.txt').open('w') as stream:
    stream.write('owned')
"""
        # Astropy 6 uses its home cache unless these XDG subdirectories exist.
        (tmp_path / 'cache' / 'astropy').mkdir(parents=True)
        (tmp_path / 'config' / 'astropy').mkdir(parents=True)
        env = dict(os.environ, XDG_CACHE_HOME=str(tmp_path / 'cache'),
                   XDG_CONFIG_HOME=str(tmp_path / 'config'))
        result = subprocess.run(
            [sys.executable, '-c', script, 'retain' if retain else 'delete'],
            check=True, env=env, capture_output=True, text=True)
        folder = Path(result.stdout.strip())
        assert folder.exists() is retain
        assert (folder / 'owned.txt').exists() is retain

    def test_cleanup_does_not_run_unrelated_exit_handlers(self):
        import atexit
        called = []

        def callback():
            called.append(True)

        atexit.register(callback)
        try:
            cache_manager.cleanup()
            assert called == []
        finally:
            atexit.unregister(callback)


    def test_cleanup_deletes_multiple_managed_folders(self, tmp_path):
        d1 = TempDir(str(tmp_path / 'dir1'))
        d2 = TempDir(str(tmp_path / 'dir2'))
        d3 = TempDir(str(tmp_path / 'dir3'))
        orig = cache_manager.DELETE_ON_EXIT
        cache_manager.DELETE_ON_EXIT = True
        try:
            cache_manager.cleanup()
        finally:
            cache_manager.DELETE_ON_EXIT = orig
        assert_path_not_exists(d1.full_path)
        assert_path_not_exists(d2.full_path)
        assert_path_not_exists(d3.full_path)


class Test_TempDir_Init:
    def test_init_relative_path(self):
        tmp = TempDir('testing')
        assert_equal(tmp.dirname, 'testing')
        assert_equal(tmp.full_path,
                     os.path.join(BaseTempDir.full_path, 'testing'))

    def test_init_absolute_path(self, tmpdir):
        tmp = TempDir(str(tmpdir))
        assert_equal(tmp.full_path, str(tmpdir))

    def test_init_creation_relative(self):
        tmp = TempDir('testing')
        assert_path_exists(tmp.full_path)

    def test_init_creation_absolute(self, tmpdir):
        tmp = TempDir(str(tmpdir))
        assert_path_exists(tmp.full_path)

    def test_init_error_parent_and_absolute(self, tmpdir):
        with pytest.raises(ValueError, match='Parent cannot be set for an '
                           'absolute dirname.'):
            TempDir(str(tmpdir), parent=BaseTempDir, delete_on_remove=False)

    def test_init_error_not_basename(self):
        with pytest.raises(ValueError, match='dirname must be a base name'):
            TempDir('testing/test', parent=BaseTempDir,
                    delete_on_remove=False)

    def test_init_error_invalid_parent(self):
        with pytest.raises(ValueError, match='a TempDir instance'):
            TempDir('testing', parent='testing', delete_on_remove=False)

class Test_TempDir_Methods:
    def test_create_folder(self):
        tmp = TempDir('testing')
        sub = tmp.create_folder('subfolder')
        assert_path_exists(sub.full_path)
        assert_equal(sub.full_path,
                     os.path.join(tmp.full_path, 'subfolder'))
        assert_is(sub.parent, tmp)

    def test_create_file(self):
        tmp = TempDir('testing')
        f = tmp.create_file('file.txt')
        assert_equal(f.full_path,
                     os.path.join(tmp.full_path, 'file.txt'))
        assert_is(f.parent, tmp)


class Test_TempDir_Delete:
    def test_delete(self):
        tmp = TempDir('testing')
        path = tmp.full_path
        assert_path_exists(path)
        tmp.delete()
        assert_path_not_exists(path)

    def test_keep_if_children_file(self):
        tmp = TempDir('testing')
        tmp.create_file('file.txt', delete_on_remove=False)
        path = tmp.full_path
        assert_path_exists(path)
        tmp.delete()
        assert_path_exists(path)

    def test_keep_if_children_folder(self):
        tmp = TempDir('testing')
        tmp.create_folder('subfolder', delete_on_remove=False)
        path = tmp.full_path
        assert_path_exists(path)
        tmp.delete()
        assert_path_exists(path)

    def test_delete_children_multi_level(self):
        tmp = TempDir('testing')
        sub = tmp.create_folder('subfolder')
        sub.create_file('file.txt', delete_on_remove=False)
        tmp.delete()
        assert_path_exists(tmp.full_path)

class Test_TempDir_Attributes:
    def test_is_removable(self):
        tmp = TempDir('testing')
        assert_true(tmp.is_removable)

    def test_is_removable_multi_level(self):
        tmp = TempDir('testing')
        sub = tmp.create_folder('subfolder', delete_on_remove=True)
        sub.create_file('file.txt', delete_on_remove=False)
        assert_false(tmp.is_removable)
        assert_false(sub.is_removable)

    def test_str(self):
        assert_equal(str(BaseTempDir), BaseTempDir.full_path)

    def test_repr(self):
        assert_equal(repr(BaseTempDir),
                     f'<TempDir: "{BaseTempDir.full_path}" at'
                     f' {hex(id(BaseTempDir))}>')

    def test_context_manager(self):
        with TempDir('testing') as tmp:
            assert_path_exists(tmp.full_path)
            fpath = tmp.full_path
        assert_path_not_exists(fpath)


class Test_TempFile_Init:
    def test_init_relative_path(self):
        tmp = TempFile('testing')
        assert_equal(tmp.filename, 'testing')
        assert_equal(tmp.full_path,
                     os.path.join(BaseTempDir.full_path, 'testing'))

    def test_init_absolute_path(self, tmpdir):
        with pytest.raises(ValueError, match='filename must be a base name, '
                           'not a full path.'):
            TempFile(str(tmpdir))

    def test_delete(self):
        tmp = TempFile('testing')
        path = tmp.full_path
        f = tmp.open('w')
        f.close()
        tmp.delete()
        assert_path_not_exists(path)

    def test_init_error_not_basename(self):
        with pytest.raises(ValueError, match='filename must be a base name'):
            TempFile('testing/test', delete_on_remove=False)

    def test_init_error_invalid_parent(self):
        with pytest.raises(ValueError, match='a TempDir instance'):
            TempFile('testing', parent='testing', delete_on_remove=False)


class Test_TempFile_Methods:
    def test_open_close(self):
        tmp = TempFile('testing')
        f = tmp.open('w')
        assert_false(f.closed)
        assert_path_exists(tmp.full_path)
        f.write('testing')
        f.close()
        assert_true(f.closed)

        f = tmp.open('r')
        assert_false(f.closed)
        assert_equal(f.read(), 'testing')
        f.close()
        assert_true(f.closed)

    def test_delete(self):
        tmp = TempFile('testing')
        f = tmp.open('w')
        f.write('testing')
        f.close()
        path = tmp.full_path
        tmp.delete()
        assert_path_not_exists(path)

    def test_context_manager(self):
        with TempFile('testing') as tmp:
            fpath = tmp.full_path
            f = tmp.open('w')
            f.write('testing')
            f.close()
            assert_path_exists(tmp.full_path)
            f = tmp.open('r')
            assert_equal(f.read(), 'testing')

        assert_path_not_exists(fpath)
        assert_true(f.closed)

    def test_close_and_exit_without_open(self, tmp_path):
        with TempDir(str(tmp_path / 'owned')) as parent:
            tmp = TempFile('unopened.txt', parent=parent)
            tmp.close()
            with tmp as entered:
                assert_is(entered, tmp)
                assert_is_none(tmp.file)


class Test_TempFile_Attributes:
    def test_is_removable(self):
        tmp = TempFile('testing')
        assert_true(tmp.is_removable)
        tmp = TempFile('testing', delete_on_remove=False)
        assert_false(tmp.is_removable)

    def test_str(self):
        tmp = TempFile('testing')
        assert_equal(str(tmp), tmp.full_path)

    def test_repr(self):
        tmp = TempFile('testing')
        assert_equal(repr(tmp),
                     f'<TempFile: "{tmp.full_path}" at {hex(id(tmp))}>')

    def test_delete_keep_logs_warning(self, caplog):
        tmp = TempFile('keep_me', delete_on_remove=False)
        with tmp.open('w') as fd:
            fd.write('keep')
        with caplog.at_level('WARNING', logger='astropop'):
            tmp.delete()
        assert_path_exists(tmp.full_path)
        assert_in('marked to be kept', caplog.text)
        os.remove(tmp.full_path)

    def test_tempdir_delete_missing_from_parent_managed(self):
        parent = TempDir('parent_missing_child')
        child = TempDir('child_missing', parent=parent)
        fpath = child.full_path
        del parent.managed[child.dirname]
        child.delete()
        assert_path_not_exists(fpath)
        parent.delete()
