# Licensed under a 3-clause BSD style license - see LICENSE.rst
# flake8: noqa: F403, F405

import os
import pytest
import numpy as np
import warnings

from astropy.io import fits
from astropop.file_collection import FitsFileGroup, list_fits_files
from astropop.framedata import FrameData
from astropop.testing import *


@pytest.fixture(scope='session')
def tmpdir(tmp_path_factory):
    fn = tmp_path_factory.mktemp('filegroups')
    files = {}
    for i in ('fits', 'fz', 'fits.gz', 'fts', 'fit'):
        folder = fn / i.replace('.', '_')
        folder.mkdir()
        files[i] = create_test_files(folder, extension=i)

    # Also create the images on the custom HDU

    tmpdir = fn / 'custom_hdu'
    tmpdir.mkdir()
    flist = []
    for i in range(10):
        fname = tmpdir / f'bias_{i+1}.fits'
        if fname.is_file():
            continue
        hdr = fits.Header({'obstype': 'bias',
                           'exptime': 0.0001,
                           'observer': 'Galileo Galileo',
                           'object': 'bias',
                           'filter': ''})
        hdul = fits.HDUList([
            fits.PrimaryHDU(),
            fits.ImageHDU(np.ones((8, 8), dtype=np.int16), hdr,
                          name='image')
            ])
        hdul.writeto(fname)
        flist.append(str(fname))
    files['custom_hdu'] = flist

    files['custom'] = []
    folder = fn / 'custom'
    folder.mkdir()
    for i in ('myfits', 'otherfits'):
        f = create_test_files(folder, extension=i)
        files['custom'].extend(f)
        files[i] = f

    return fn, files


def create_test_files(tmpdir, extension='fits'):
    """Create dummy test files for testing."""
    files_list = []
    # create 10 bias files
    for i in range(10):
        iname = f'bias_{i}.{extension}'
        fname = tmpdir / iname
        if fname.is_file():
            continue
        with warnings.catch_warnings():
            warnings.simplefilter('ignore',
                                  category=fits.verify.VerifyWarning)
            hdr = fits.Header({'obstype': 'bias',
                               'exptime': 0.0001,
                               'observer': 'Galileo Galileo',
                               'object': 'bias',
                               'filter': '',
                               'space key': 1,
                               'image': iname})
            hdu = fits.PrimaryHDU(np.ones((8, 8), dtype=np.int16), hdr)
            hdu.writeto(fname)
        files_list.append(str(fname))

    # create 10 flat V files
    for i in range(10):
        iname = f'flat_{i}_v.{extension}'
        fname = tmpdir / iname
        if fname.is_file():
            continue
        hdr = fits.Header({'obstype': 'flat',
                           'exptime': 10.0,
                           'observer': 'Galileo Galileo',
                           'object': 'flat',
                           'filter': 'V',
                           'space key': 1,
                           'image': iname})
        hdu = fits.PrimaryHDU(np.ones((8, 8), dtype=np.int16), hdr)
        hdu.writeto(fname)
        files_list.append(str(fname))

    # create 10 object V files
    for i in range(10):
        iname = f'object_{i}_v.{extension}'
        fname = tmpdir / iname
        if fname.is_file():
            continue
        hdr = fits.Header({'obstype': 'science',
                           'exptime': 1.0,
                           'observer': 'Galileo Galileo',
                           'object': 'Moon',
                           'filter': 'V',
                           'space key': 1,
                           'image': iname})
        hdu = fits.PrimaryHDU(np.ones((8, 8), dtype=np.int16), hdr)
        hdu.writeto(fname)
        files_list.append(str(fname))

    return files_list


class Test_FitsFileGroup():
    def test_fg_creation_empty(self):
        fg = FitsFileGroup()
        assert_is_instance(fg, FitsFileGroup)
        assert_equal(len(fg), 0)

    def test_fg_create_filegroup(self, tmpdir):
        tmpdir, flist = tmpdir
        fg = FitsFileGroup(location=tmpdir/'fits_gz', compression=True)
        assert_is_instance(fg, FitsFileGroup)
        assert_equal(len(fg), 30)
        assert_equal(sorted(fg.files), sorted(flist['fits.gz']))

    def test_fg_create_filegroup_without_compression(self, tmpdir):
        tmpdir, flist = tmpdir
        fg = FitsFileGroup(location=tmpdir/'fits', compression=False)
        assert_is_instance(fg, FitsFileGroup)
        assert_equal(len(fg), 30)
        assert_equal(sorted(fg.files), sorted(flist['fits']))

        # Default is False
        fg = FitsFileGroup(location=tmpdir/'fits')
        assert_is_instance(fg, FitsFileGroup)
        assert_equal(len(fg), 30)
        assert_equal(sorted(fg.files), sorted(flist['fits']))

    def test_fg_creation_files(self, tmpdir):
        tmpdir, flist = tmpdir
        fg = FitsFileGroup(files=flist['fits'])
        assert_is_instance(fg, FitsFileGroup)
        assert_equal(len(fg), 30)
        assert_equal(sorted(fg.files), sorted(flist['fits']))

    def test_fg_creation_files_and_location_error(self, tmpdir):
        tmpdir, flist = tmpdir
        with pytest.raises(ValueError,
                           match='You can only specify either files or '
                           'location.'):
            _fg = FitsFileGroup(location=tmpdir/'fits', files=flist['fits'])

    def test_fg_creation_no_std_extension(self, tmpdir):
        tmpdir, flist = tmpdir
        fg = FitsFileGroup(location=tmpdir/'fts')
        assert_is_instance(fg, FitsFileGroup)
        assert_equal(len(fg), 30)
        assert_equal(sorted(fg.files), sorted(flist['fts']))

        fg = FitsFileGroup(location=tmpdir/'fit')
        assert_is_instance(fg, FitsFileGroup)
        assert_equal(len(fg), 30)
        assert_equal(sorted(fg.files), sorted(flist['fit']))

        fg = FitsFileGroup(location=tmpdir/'fz')
        assert_is_instance(fg, FitsFileGroup)
        assert_equal(len(fg), 30)
        assert_equal(sorted(fg.files), sorted(flist['fz']))

    def test_fg_creation_glob_include_exclude(self, tmpdir):
        tmpdir, flist = tmpdir
        # only bias
        fg = FitsFileGroup(location=tmpdir/'fits', glob_include='*bias*')
        assert_is_instance(fg, FitsFileGroup)
        assert_equal(len(fg), 10)
        assert_equal(sorted(fg.files), sorted(flist['fits'][:10]))

        # everything except bias
        fg = FitsFileGroup(location=tmpdir/'fits', glob_exclude='*bias*')
        assert_is_instance(fg, FitsFileGroup)
        assert_equal(len(fg), 20)
        assert_equal(sorted(fg.files), sorted(flist['fits'][10:]))

    @pytest.mark.parametrize('hdu', [1, 'image'])
    def test_fg_creation_custom_hdu(self, tmpdir, hdu):
        tmpdir, flist = tmpdir
        fg = FitsFileGroup(location=str(tmpdir/'custom_hdu'), ext=hdu)
        assert_is_instance(fg, FitsFileGroup)
        assert_equal(len(fg), 10)
        assert_equal(sorted(fg.files), sorted(flist['custom_hdu']))
        for k in ('object', 'exptime', 'observer', 'filter'):
            assert_in(k, fg.summary.colnames)
        for i in fg.summary:
            assert_equal(i['object'], 'bias')

    def test_fg_filtered_single_key(self, tmpdir):
        tmpdir, flist = tmpdir
        fg = FitsFileGroup(location=tmpdir/'fits', compression=False)
        bias_files = flist['fits'][:10]
        flat_files = flist['fits'][10:20]
        sci_files = flist['fits'][20:]

        # object keyword
        fg_b = fg.filtered({'object': 'bias'})
        assert_equal(len(fg_b), 10)
        assert_equal(sorted(fg_b.files),
                     sorted(bias_files))

        # filter keyword
        fg_v = fg.filtered({'filter': 'V'})
        assert_equal(len(fg_v), 20)
        assert_equal(sorted(fg_v.files),
                     sorted(flat_files + sci_files))

        # Hierarch key with space
        fg_s = fg.filtered({'space key': 1})
        assert_equal(len(fg_s), 30)
        assert_equal(sorted(fg_s.files),
                     sorted(bias_files + flat_files + sci_files))

    def test_fg_filtered_multiple_key(self, tmpdir):
        tmpdir, flist = tmpdir
        fg = FitsFileGroup(location=tmpdir/'fits', compression=False)
        nfg = fg.filtered({'object': 'Moon',
                           'exptime': 1.0,
                           'image': 'object_4_v.fits'})
        assert_equal(len(nfg), 1)
        assert_equal(nfg.files, [flist['fits'][24]])

    def test_fg_filtered_empty(self, tmpdir):
        tmpdir, flist = tmpdir
        fg = FitsFileGroup(location=tmpdir/'fits', compression=False)

        # non existing key
        with pytest.raises(KeyError):
            nfg = fg.filtered({'NON-EXISTING': 1})

        # existing but not matched
        nfg = fg.filtered({'object': 'Sun'})
        assert_is_instance(nfg, FitsFileGroup)
        assert_equal(len(nfg), 0)
        assert_equal(nfg.files, [])

    def test_fg_getitem_column(self, tmpdir):
        tmpdir, flist = tmpdir
        fg = FitsFileGroup(location=tmpdir/'fits', compression=False)
        obj_column = fg['object']
        assert_equal(sorted(obj_column),
                     sorted(['bias']*10+['flat']*10+['Moon']*10))

    def test_fg_getitem_single_file(self, tmpdir):
        tmpdir, flist = tmpdir
        fg = FitsFileGroup(location=tmpdir/'fits', compression=False)
        row = fg[1]
        assert_is_instance(row, FitsFileGroup)
        assert_equal(len(row), 1)
        assert_equal(row.files, [flist['fits'][1]])

    def test_fg_getitem_slice(self, tmpdir):
        tmpdir, flist = tmpdir
        fg = FitsFileGroup(location=tmpdir/'fits', compression=False)
        row = fg[2:5]
        assert_is_instance(row, FitsFileGroup)
        assert_equal(len(row), 3)
        assert_equal(row.files, flist['fits'][2:5])

    def test_fg_getitem_array_or_tuple(self, tmpdir):
        tmpdir, flist = tmpdir
        flist = flist['fits']
        files = [flist[2], flist[4]]
        fg = FitsFileGroup(location=tmpdir/'fits', compression=False)

        row = fg[[2, 4]]
        assert_is_instance(row, FitsFileGroup)
        assert_equal(len(row), 2)
        assert_equal(row.files, files)

        row = fg[np.array([2, 4])]
        assert_is_instance(row, FitsFileGroup)
        assert_equal(len(row), 2)
        assert_equal(row.files, files)

    def test_fg_getitem_empty(self, tmpdir):
        tmpdir, flist = tmpdir
        fg = FitsFileGroup(location=tmpdir/'fits', compression=False)
        row = fg[[]]
        assert_is_instance(row, FitsFileGroup)
        assert_equal(len(row), 0)
        assert_equal(row.files, [])

    def test_fg_getitem_keyerror(self, tmpdir):
        tmpdir, flist = tmpdir
        fg = FitsFileGroup(location=tmpdir/'fits', compression=False)
        with pytest.raises(KeyError):
            fg['NonExistingKey']

    def test_fg_getitem_keyerror_type(self, tmpdir):
        tmpdir, flist = tmpdir
        fg = FitsFileGroup(location=tmpdir/'fits', compression=False)
        with pytest.raises(KeyError):
            fg[1.0]

    def test_fg_setitem_str(self, tmpdir):
        tmpdir, flist = tmpdir
        fg = FitsFileGroup(location=tmpdir/'fits', compression=False)
        fg.add_column('new_column')
        fg['new_column'] = ['test']*len(fg)
        assert_equal(sorted(fg['new_column']), ['test']*len(fg))

    def test_fg_setitem_tuple(self, tmpdir):
        tmpdir, flist = tmpdir
        fg = FitsFileGroup(location=tmpdir/'fits', compression=False)
        fg.add_column('new_column', values=['test']*len(fg))
        fg['new_column', -1] = 'test1'
        expect = ['test']*len(fg)
        expect[-1] = 'test1'
        assert_equal(sorted(fg['new_column']), expect)

    def test_fg_group_by(self, tmpdir):
        tmpdir, flist = tmpdir
        fg = FitsFileGroup(location=tmpdir/'fits', compression=False)
        for i in fg.group_by('object'):
            assert_is_instance(i, FitsFileGroup)
            assert_equal(len(i.values('object', unique=True)), 1)
            assert_in(i.values('object', unique=True)[0],
                      ['bias', 'flat', 'Moon'])
            assert_equal(len(i), 10)

    def test_fg_group_by_used_id(self, tmpdir):
        tmpdir, flist = tmpdir
        fg = FitsFileGroup(location=tmpdir/'fits', compression=False)
        fg.add_column('id', values=np.arange(len(fg)))
        for i in fg.group_by('object'):
            assert_is_instance(i, FitsFileGroup)
            assert_equal(len(i.values('object', unique=True)), 1)
            assert_in(i.values('object', unique=True)[0],
                      ['bias', 'flat', 'Moon'])
            assert_equal(len(i), 10)

    def test_fg_remove_file_int(self, tmpdir):
        tmpdir, flist = tmpdir
        fg = FitsFileGroup(location=tmpdir/'fits', compression=False)

        fg.remove_file(0)
        assert_equal(len(fg), 29)
        assert_equal(fg.files, flist['fits'][1:])

        fg.remove_file(-1)
        assert_equal(len(fg), 28)
        assert_equal(fg.files, flist['fits'][1:-1])

    def test_fg_remove_file_str(self, tmpdir):
        tmpdir, flist = tmpdir
        fg = FitsFileGroup(location=tmpdir/'fits', compression=False)

        fg.remove_file(flist['fits'][0])
        assert_equal(len(fg), 29)
        assert_equal(fg.files, flist['fits'][1:])

        fg.remove_file(flist['fits'][-1])
        assert_equal(len(fg), 28)
        assert_equal(fg.files, flist['fits'][1:-1])

        with pytest.raises(ValueError, match='file not in group'):
            fg.remove_file('NonExistingFile')


class Test_FitsFileGroup_Properties():
    def test_fg_keys(self, tmpdir):
        tmpdir, flist = tmpdir
        fg = FitsFileGroup(location=tmpdir/'fits', compression=False)
        assert_equal(fg.keys,
                     ['__file', 'simple', 'bitpix', 'naxis', 'naxis1',
                      'naxis2', 'obstype', 'exptime', 'observer', 'object',
                      'filter', 'space key', 'image'])


class Test_ListFitsFiles():
    def test_list_custom_extension(self, tmpdir):
        tmpdir, flist = tmpdir
        found_files = list_fits_files(tmpdir/'custom',
                                      fits_extensions='.myfits')
        assert_equal(sorted(found_files), sorted(flist['myfits']))

        found_files = list_fits_files(tmpdir/'custom',
                                      fits_extensions=['.myfits',
                                                       '.otherfits'])
        assert_equal(sorted(found_files), sorted(flist['custom']))

    @pytest.mark.parametrize('ext', ['fits', 'fz', 'fit', 'fts'])
    def test_list_no_extension(self, tmpdir, ext):
        tmpdir, flist = tmpdir
        found_files = list_fits_files(tmpdir/f'{ext}')
        assert_equal(sorted(found_files), sorted(flist[ext]))

    def test_list_glob_include(self, tmpdir):
        tmpdir, flist = tmpdir
        found_files = list_fits_files(tmpdir/'fits', glob_include='*bias*')
        # must find only bias
        assert_equal(sorted(found_files), sorted(flist['fits'][:10]))

    def test_list_glob_exclude(self, tmpdir):
        tmpdir, flist = tmpdir
        found_files = list_fits_files(tmpdir/'fits', glob_exclude='*bias*')
        # find everything except bias
        assert_equal(sorted(found_files), sorted(flist['fits'][10:]))


class Test_FitsFileGroup_Paths():
    def test_fg_full_path_file(self, tmpdir):
        tmpdir, flist = tmpdir
        fg = FitsFileGroup(location=tmpdir/'fits', compression=False)
        for i in range(len(fg)):
            assert_equal(fg.full_path(i), str(flist['fits'][i]))
        for f in fg.files:
            assert_equal(fg.full_path(f), str(f))

    def test_fg_full_path_file_db(self, tmpdir):
        tmpdir, flist = tmpdir
        fg = FitsFileGroup(location=tmpdir/'fits', compression=False,
                           database=tmpdir/'fits'/'database.db')

        for i in range(len(fg)):
            assert_equal(fg.full_path(i), str(flist['fits'][i]))
        for f in fg.files:
            assert_equal(fg.full_path(f), str(f))

        # but the files must be stored relativelly in database
        for i in range(len(fg)):
            assert_equal(fg['__file'][i],
                         os.path.relpath(flist['fits'][i], tmpdir/'fits'))

    def test_fg_relative_path_file(self, tmpdir):
        # no database means full paths
        tmpdir, flist = tmpdir
        fg = FitsFileGroup(location=tmpdir/'fits', compression=False)
        for i in range(len(fg)):
            assert_equal(fg.relative_path(flist['fits'][i]), flist['fits'][i])

        for f in fg.files:
            assert_equal(fg.relative_path(f), f)

    def test_fg_relative_path_file_db(self, tmpdir):
        # database means relative paths
        tmpdir, flist = tmpdir
        fg = FitsFileGroup(location=tmpdir/'fits', compression=False,
                           database=tmpdir/'fits'/'database.db')
        for i in range(len(fg)):
            assert_equal(fg.relative_path(flist['fits'][i]),
                         os.path.relpath(flist['fits'][i], tmpdir/'fits'))

        for f in fg.files:
            assert_equal(fg.relative_path(f),
                         os.path.relpath(f, tmpdir/'fits'))


class Test_FitsFileGroup_Yielders:
    def test_fg_yield_files(self, tmpdir):
        tmpdir, flist = tmpdir
        fg = FitsFileGroup(location=tmpdir/'fits', compression=False)
        for i, f in enumerate(fg.hdus()):
            with fits.open(flist['fits'][i]) as hdul:
                h = hdul[0]
                assert_is_instance(f, fits.PrimaryHDU)
                assert_equal(f.data, h.data)
                assert_equal(f.header, h.header)

    def test_fg_yield_headers(self, tmpdir):
        tmpdir, flist = tmpdir
        fg = FitsFileGroup(location=tmpdir/'fits', compression=False)
        for i, h in enumerate(fg.headers()):
            assert_is_instance(h, fits.Header)
            assert_equal(h, fits.getheader(flist['fits'][i]))

    def test_fg_yield_data(self, tmpdir):
        tmpdir, flist = tmpdir
        fg = FitsFileGroup(location=tmpdir/'fits', compression=False)
        for i, d in enumerate(fg.data()):
            assert_is_instance(d, np.ndarray)
            assert_equal(d, fits.getdata(flist['fits'][i]))

    def test_fg_yield_framedata(self, tmpdir):
        tmpdir, flist = tmpdir
        fg = FitsFileGroup(location=tmpdir/'fits', compression=False)
        for i, d in enumerate(fg.framedata()):
            assert_is_instance(d, FrameData)
            frame = FrameData(fits.getdata(flist['fits'][i]),
                              header=fits.getheader(flist['fits'][i]))
            assert_equal(d.data, frame.data)
            assert_equal(d.header, frame.header)

    def test_fg_yield_headers_disk_db(self, tmp_path):
        f1 = tmp_path / 'a.fits'
        fits.PrimaryHDU(np.ones((2, 2))).writeto(f1)
        fg = FitsFileGroup(location=tmp_path, database=tmp_path / 'index.db')
        headers = list(fg.headers())
        assert_equal(len(headers), 1)
        assert_equal(headers[0]['NAXIS1'], 2)

    def test_fg_unknown_kwarg_and_copy_and_edge_cases(self, tmp_path, monkeypatch, caplog):
        import copy
        import sqlite3

        with pytest.raises(ValueError, match='Unknown parameter: bad_arg'):
            FitsFileGroup(bad_arg=True)

        good = tmp_path / 'good.fits'
        fits.PrimaryHDU(np.ones((2, 2))).writeto(good)
        bad = tmp_path / 'corrupt.fits'
        bad.write_text('not a fits file')

        with caplog.at_level('ERROR', logger='astropop'):
            fg = FitsFileGroup(location=tmp_path, show_progress_bar=True)
        assert_in('Error reading file', caplog.text)
        assert_equal(len(fg), 1)

        fg_copy = copy.copy(fg)
        assert_equal(fg_copy.files, fg.files)

        # Cover the sqlite OperationalError fallback in filtered.
        def raise_operational_error(*args, **kwargs):
            raise sqlite3.OperationalError('db error')

        monkeypatch.setattr(fg._table, 'select', raise_operational_error)
        assert_equal(len(fg.filtered({'object': 'x'})), 0)

        fg.update()
        assert_equal(len(fg), 1)

    def test_fg_closes_fits_handles_and_validates_ret_type(self, tmp_path, monkeypatch):
        f1 = tmp_path / 'img1.fits'
        f2 = tmp_path / 'img2.fits'
        fits.PrimaryHDU(np.ones((3, 3), dtype=np.float32)).writeto(f1)
        fits.HDUList([
            fits.PrimaryHDU(),
            fits.ImageHDU(np.full((3, 3), 2.0, dtype=np.float32), name='SCI', ver=2),
        ]).writeto(f2)

        opened_hduls = []
        real_open = fits.open

        def tracking_open(*args, **kwargs):
            hdul = real_open(*args, **kwargs)
            opened_hduls.append(hdul)
            return hdul

        monkeypatch.setattr(fits, 'open', tracking_open)

        fg = FitsFileGroup(files=[f1])
        headers = list(fg.headers())
        arrays = list(fg.data())
        hdus = list(fg.hdus())
        assert_equal(len(headers), 1)
        assert_equal(arrays[0].shape, (3, 3))
        assert_equal(hdus[0].data.shape, (3, 3))
        assert_true(len(opened_hduls) >= 4)
        for hdul in opened_hduls:
            assert_true(hdul._file is None or hdul._file.closed)

        # Empty PrimaryHDU yields None data cleanly
        fg_empty = FitsFileGroup(files=[f2], ext=0)
        assert_equal(list(fg_empty.data()), [None])
        empty_hdus = list(fg_empty.hdus())
        assert_is_none(empty_hdus[0].data)

        # Invalid ret_type raises ValueError eagerly
        with pytest.raises(ValueError, match='Invalid ret_type'):
            fg._intern_yelder(ret_type='invalid')
        with pytest.raises(ValueError, match='Invalid ret_type'):
            fg._intern_yelder(ret_type=None)


class Test_FitsFileGroup_Regressions:
    def test_list_fits_files_metachars_multiple_globs_and_generators(self, tmp_path):
        bracket_dir = tmp_path / 'night[1]'
        bracket_dir.mkdir()
        b_file = bracket_dir / 'bias_01.fits'
        f_file = bracket_dir / 'flat_01.fits'
        s_file = bracket_dir / 'sci_01.fts'
        fits.PrimaryHDU(np.zeros((2, 2))).writeto(b_file)
        fits.PrimaryHDU(np.ones((2, 2))).writeto(f_file)
        fits.PrimaryHDU(np.full((2, 2), 2)).writeto(s_file)

        # Directory with bracket metacharacters
        found_all = list_fits_files(bracket_dir)
        assert_equal(found_all, sorted([str(b_file), str(f_file), str(s_file)]))

        # Multiple glob_include patterns combine with logical OR and accept generators
        found_inc = list_fits_files(
            bracket_dir,
            fits_extensions=(ext for ext in ('.fits', '.fts')),
            glob_include=(pat for pat in ('*bias*', '*sci*')),
        )
        assert_equal(found_inc, sorted([str(b_file), str(s_file)]))

        # Multiple glob_exclude patterns and empty extensions
        found_exc = list_fits_files(
            bracket_dir,
            glob_exclude=['*bias*', '*flat*'],
        )
        assert_equal(found_exc, [str(s_file)])
        assert_equal(list_fits_files(bracket_dir, fits_extensions=[]), [])

    def test_init_update_and_structured_metadata_roundtrip(self, tmp_path):
        db_path = tmp_path / 'headers.db'
        f1 = tmp_path / 'bias_1.myfits'
        f2 = tmp_path / 'flat_1.otherfits'
        for path, name in ((f1, 'bias'), (f2, 'flat')):
            fits.HDUList([
                fits.PrimaryHDU(),
                fits.ImageHDU(np.ones((2, 2)), header=fits.Header({'OBJECT': name}),
                              name='SCI', ver=2),
            ]).writeto(path)

        fg = FitsFileGroup(
            location=tmp_path,
            ext=('SCI', 2),
            fits_ext=['.myfits', '.otherfits'],
            glob_include=['*bias*', '*flat*'],
            glob_exclude='json:ignore*',
            database=db_path,
        )
        assert_equal(len(fg), 2)
        del fg

        # Reopen without update=True keeps cached 2 rows even after adding a 3rd file
        f3 = tmp_path / 'bias_2.myfits'
        fits.HDUList([
            fits.PrimaryHDU(),
            fits.ImageHDU(np.ones((2, 2)), header=fits.Header({'OBJECT': 'bias2'}),
                          name='SCI', ver=2),
        ]).writeto(f3)

        reopened = FitsFileGroup(database=db_path, update=False)
        assert_equal(len(reopened), 2)
        assert_equal(reopened._ext, ('SCI', 2))
        del reopened

        refreshed = FitsFileGroup(database=db_path, update=True)
        assert_equal(len(refreshed), 3)
        assert_equal(len(list(refreshed.headers())), 3)
        del refreshed

        # Also check np.int64 ext encoding
        fg_np_ext = FitsFileGroup(files=[f1], ext=np.int64(0))
        assert_equal(len(fg_np_ext), 1)

    def test_copy_slice_filtered_update_and_override_fallbacks(self, tmp_path):
        f_plain = tmp_path / 'a.fits'
        f_gz = tmp_path / 'b.fits.gz'
        fits.PrimaryHDU(np.ones((2, 2)), header=fits.Header({'OBJECT': 'A'})).writeto(f_plain)
        fits.PrimaryHDU(np.ones((2, 2)), header=fits.Header({'OBJECT': 'B'})).writeto(f_gz)

        fg = FitsFileGroup(location=tmp_path, compression=True, show_progress_bar=False)
        assert_equal(len(fg), 2)

        # Derived groups preserve _progress and can call .update()
        sliced = fg[0:1]
        filtered = fg.filtered({'OBJECT': 'A'})
        grouped = next(fg.group_by('object'))
        for sub in (sliced, filtered, grouped):
            sub.update(files=[f_plain])
            assert_equal(len(sub), 1)

        # Disabling compression in update() must override stored compression=True
        fg.update(compression=False)
        assert_equal(fg.files, [str(f_plain)])

        # Passing files=[...] to update() on a location-backed group must not raise ValueError
        fg.update(files=[f_gz])
        assert_equal(fg.files, [str(f_gz)])

    def test_in_memory_path_objects_and_bool_int_indexing(self, tmp_path):
        from pathlib import Path

        f1 = tmp_path / 'one.fits'
        f2 = tmp_path / 'two.fits'
        fits.PrimaryHDU(np.ones((2, 2)), header=fits.Header({'OBJECT': 'one'})).writeto(f1)
        fits.PrimaryHDU(np.ones((2, 2)), header=fits.Header({'OBJECT': 'two'})).writeto(f2)

        fg = FitsFileGroup()
        assert_equal(fg.relative_path(Path(f1)), str(f1))
        fg.add_file(Path(f1))
        fg.add_file(Path(f2))
        assert_equal(len(fg), 2)
        assert_equal(fg.full_path(Path(f1)), str(f1))
        assert_equal(fg.full_path(np.int64(0)), str(f1))

        # Scalar booleans are rejected across indexing, full_path, and remove_file
        for bad_bool in (True, False, np.bool_(True)):
            with pytest.raises(KeyError):
                _ = fg[bad_bool]
            with pytest.raises(TypeError):
                fg.full_path(bad_bool)
            with pytest.raises(TypeError):
                fg.remove_file(bad_bool)

        # np.integer and 1D boolean mask indexing work cleanly
        assert_equal(fg[np.int64(1)].files, [str(f2)])
        assert_equal(fg[np.array([False, True])].files, [str(f2)])
        with pytest.raises(IndexError):
            _ = fg[np.array([True])]

        # Path and np.integer removal work on in-memory DB
        fg.remove_file(Path(f1))
        assert_equal(fg.files, [str(f2)])
        fg.remove_file(np.int64(0))
        assert_equal(len(fg), 0)

    def test_sqlite_table_edge_cases_and_legacy_b32(self, tmp_path):
        import base64
        import sqlite3

        f1 = tmp_path / 'a.fits'
        f2 = tmp_path / 'b.fits'
        f3 = tmp_path / 'c.fits'
        fits.PrimaryHDU(
            np.ones((2, 2)),
            header=fits.Header({'OBJECT': 'star1', 'OPTKEY': 'keep'}),
        ).writeto(f1)
        fits.PrimaryHDU(
            np.ones((2, 2)),
            header=fits.Header({'OBJECT': 'star2'}),
        ).writeto(f2)
        fits.PrimaryHDU(
            np.ones((2, 2)),
            header=fits.Header({'OBJECT': 'star3', 'OPTKEY': 'keep'}),
        ).writeto(f3)

        fg = FitsFileGroup(files=[f1, f2, f3])

        # Empty filtered summary retains colnames, 0 rows
        empty_sub = fg.filtered({'object': 'missing'})
        assert_equal(len(empty_sub.summary), 0)
        assert_in('object', empty_sub.summary.colnames)

        # Filtering by None matches NULL entries via IS NULL
        null_sub = fg.filtered({'optkey': None})
        assert_equal(null_sub.files, [str(f2)])

        # Remove first row then filter & re-index in non-monotonic order
        fg.remove_file(0)
        assert_equal(fg.filtered({'object': 'star3'}).files, [str(f3)])
        reordered = fg[[1, 0]]
        assert_equal(reordered.files, [str(f3), str(f2)])

        # Assigning a new column directly creates and populates it; existing errors propagate
        fg['direct_col'] = [np.bool_(True), np.bool_(False)]
        assert_equal(fg['direct_col'], [1, 0])
        with pytest.raises(ValueError, match='already exists'):
            fg.add_column('direct_col')
        with pytest.raises(ValueError, match='same length'):
            fg.add_column('bad_len', values=[1])
        with pytest.raises(ValueError, match='same length'):
            fg['direct_col'] = [True]
        with pytest.raises(KeyError):
            fg._table[('direct_col', True)] = 1
        with pytest.raises(KeyError):
            fg._table[123] = 1
        with pytest.raises(IndexError):
            fg.remove_file(99)
        with pytest.raises(KeyError):
            fg._db.add_rows('headers', {'no_such_col': 1}, add_columns=False)
        with pytest.raises(TypeError):
            fg.filtered({'object': object()})

        # Legacy Base32-encoded column names in existing SQLite DBs remain readable
        legacy_db = tmp_path / 'legacy.db'
        b32_name = '__b32__' + base64.b32encode(b'space key').decode('ascii').rstrip('=')
        con = sqlite3.connect(legacy_db)
        con.execute(
            'CREATE TABLE astropop_metadata (__id__ INTEGER PRIMARY KEY AUTOINCREMENT, '
            'glob_include, glob_exclude, location, compression, ext, fits_ext);'
        )
        con.execute(
            'INSERT INTO astropop_metadata (glob_include, glob_exclude, location, '
            'compression, ext, fits_ext) VALUES (?, ?, ?, ?, ?, ?);',
            (None, None, None, 0, 0, None),
        )
        con.execute(
            f'CREATE TABLE headers (__id__ INTEGER PRIMARY KEY AUTOINCREMENT, '
            f'__file, "{b32_name}");'
        )
        con.execute(
            f'INSERT INTO headers (__file, "{b32_name}") VALUES (?, ?);',
            ('a.fits', 7),
        )
        con.commit()
        con.close()

        reopened_legacy = FitsFileGroup(database=legacy_db)
        assert_in('space key', reopened_legacy.keys)
        assert_equal(reopened_legacy['space key'], [7])
        assert_equal(reopened_legacy.filtered({'SPACE KEY': 7}).files, [str(f1)])
        del reopened_legacy
