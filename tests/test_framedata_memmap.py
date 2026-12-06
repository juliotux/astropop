# Licensed under a 3-clause BSD style license - see LICENSE.rst
# flake8: noqa: F403, F405

import os
import pytest
from astropop.framedata._memmap import create_array_memmap, \
                                       delete_array_memmap, \
                                       reset_memmap_array
import numpy as np

from astropop.testing import *


class TestMemmapCreation:
    a = np.ones((30, 30), dtype='i4')
    b = np.ones((30, 30), dtype='f4')*2
    c = np.ones((30, 30), dtype='f8')*3.14

    def test_create_memmap_none_filename(self):
        with pytest.raises(ValueError, match='None filename'):
            create_array_memmap(None, self.a)

    def test_create_memmap_simple(self, tmpdir):
        f = os.path.join(tmpdir, 'testarray.npy')
        b = create_array_memmap(f, self.a)
        assert_is_instance(b, np.memmap)
        assert_equal(self.a, b)
        assert_equal(b.dtype, self.a.dtype)
        assert_true(os.path.exists(f))

    def test_create_memmap_dtype(self, tmpdir):
        # numpy dtype
        f = os.path.join(tmpdir, 'testarray.npy')
        b = create_array_memmap(f, self.c, dtype='f4')
        assert_is_instance(b, np.memmap)
        assert_almost_equal(self.c, b)
        assert_equal(b.dtype, np.dtype('f4'))
        assert_true(os.path.exists(f))

        # python dtype
        f = os.path.join(tmpdir, 'testarray2.npy')
        b = create_array_memmap(f, self.a, dtype=bool)
        assert_is_instance(b, np.memmap)
        assert_equal(self.a, b)
        assert_equal(b.dtype, bool)

    def test_create_memmap_none(self, tmpdir):
        # None should not be memmaped
        f = os.path.join(tmpdir, 'testarray.npy')
        b = create_array_memmap(f, None)
        assert_is_none(b)
        assert_is_not_instance(b, np.memmap)
        assert_false(os.path.exists(f))

    def test_create_memmap_scalar(self, tmpdir):
        # Scalar should not be memmaped
        f = os.path.join(tmpdir, 'testarray.npy')
        b = create_array_memmap(f, 1)
        assert_is_not_instance(b, np.ndarray)
        assert_equal(b, 1)
        assert_false(os.path.exists(f))


class TestMemmapDeletion:
    a = np.ones((30, 30), dtype='i4')

    @pytest.mark.parametrize('read', [True, False])
    def test_delete_closes_mapping_before_remove(self, tmp_path, monkeypatch,
                                                read):
        filename = tmp_path / 'testarray.npy'
        values = np.arange(12, dtype='i4').reshape(3, 4)
        array = create_array_memmap(filename, values)
        mapping = array._mmap
        remove = os.remove

        def remove_closed_file(path):
            # Model Windows' refusal to unlink a file with an open mapping,
            # even on systems where unlinking such a file is allowed.
            if not mapping.closed:
                raise PermissionError('Cannot remove an open memory map')
            remove(path)

        monkeypatch.setattr(os, 'remove', remove_closed_file)
        result = delete_array_memmap(array, read=read, remove=True)
        assert_true(mapping.closed)
        assert_false(filename.exists())
        if read:
            assert_equal(result, values)
            assert_equal(result.dtype, values.dtype)
        else:
            assert_is_none(result)

    def test_delete_memmap_read_no_remove(self, tmpdir):
        f = os.path.join(tmpdir, 'testarray.npy')
        b = create_array_memmap(f, self.a)
        # Deletion
        d = delete_array_memmap(b, read=True, remove=False)
        assert_is_not_instance(d, np.memmap)
        assert_is_instance(d, np.ndarray)
        assert_equal(self.a, d)
        assert_true(os.path.exists(f))
        # Reading for a copy must leave the source mapping usable.
        b[0, 0] = 2
        assert_equal(d[0, 0], 1)
        assert_equal(b[0, 0], 2)
        assert_false(b._mmap.closed)

    def test_delete_memmap_read_remove(self, tmpdir):
        f = os.path.join(tmpdir, 'testarray.npy')
        b = create_array_memmap(f, self.a)
        # Deletion
        d = delete_array_memmap(b, read=True, remove=True)
        assert_is_not_instance(d, np.memmap)
        assert_is_instance(d, np.ndarray)
        assert_equal(self.a, d)
        assert_false(os.path.exists(f))

    def test_delete_memmap_no_read_no_remove(self, tmpdir):
        f = os.path.join(tmpdir, 'testarray.npy')
        b = create_array_memmap(f, self.a)
        # Deletion
        d = delete_array_memmap(b, read=False, remove=False)
        assert_is_none(d)
        assert_true(os.path.exists(f))

    def test_delete_memmap_no_read_remove(self, tmpdir):
        f = os.path.join(tmpdir, 'testarray.npy')
        b = create_array_memmap(f, self.a)
        # Deletion
        d = delete_array_memmap(b, read=False, remove=True)
        assert_is_none(d)
        assert_false(os.path.exists(f))

    def test_delete_memmap_none(self):
        d = delete_array_memmap(None)
        assert_is_none(d)

    def test_delete_memmap_scalar(self):
        d = delete_array_memmap(1)
        assert_equal(d, 1)


class TestMemmapReset:
    a = np.ones((30, 30), dtype='i4')
    b = np.ones((30, 30), dtype='f4')*2

    def test_reset_memmap(self, tmpdir):
        f = os.path.join(tmpdir, 'testarray.npy')
        b = create_array_memmap(f, self.a)
        b = reset_memmap_array(b, self.b)
        assert_equal(b, self.b)
        assert_equal(b.dtype, self.b.dtype)
        assert_true(os.path.exists(f))

    def test_reset_memmap_none(self, tmpdir):
        f = os.path.join(tmpdir, 'testarray.npy')
        b = create_array_memmap(f, self.a)
        b = reset_memmap_array(b, None)
        assert_is_none(b)
        assert_false(os.path.exists(f))

    def test_reset_memmap_scalar(self, tmpdir):
        f = os.path.join(tmpdir, 'testarray.npy')
        b = create_array_memmap(f, self.a)
        b = reset_memmap_array(b, 1)
        assert_is_not_instance(b, np.ndarray)
        assert_equal(b, 1)
        assert_false(os.path.exists(f))

    def test_reset_memmap_dtype(self, tmpdir):
        f = os.path.join(tmpdir, 'testarray.npy')
        b = create_array_memmap(f, self.a)
        b = reset_memmap_array(b, self.b, dtype='f8')
        assert_equal(b, self.b)
        assert_equal(b.dtype, np.dtype('f8'))
        assert_true(os.path.exists(f))

    @pytest.mark.parametrize('order', ['<', '>', '='])
    def test_reset_memmap_dtype_nonative(self, tmpdir, order):
        f = os.path.join(tmpdir, 'testarray.npy')
        b = create_array_memmap(f, self.a.astype(order+'f4'))
        b = reset_memmap_array(b, self.b)
        assert_equal(b, self.b)
        assert_true(b.dtype.isnative)
        assert_true(os.path.exists(f))
        delete_array_memmap(b, read=False, remove=True)

        b = reset_memmap_array(b, self.b, dtype=order+'f8')
        assert_equal(b, self.b)
        assert_true(b.dtype.isnative)
        assert_true(os.path.exists(f))


def test_setup_filename_invalid_cache_folder():
    from astropop.framedata import FrameData
    from astropop.framedata.framedata import setup_filename

    frame = FrameData(np.ones((2, 2)))
    with pytest.raises(ValueError, match='cache_folder must be a string or a TempDir'):
        setup_filename(frame, cache_folder=123)
