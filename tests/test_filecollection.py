# Licensed under a 3-clause BSD style license - see LICENSE.rst

import os
import warnings

import numpy as np
import pytest
from astropy import __version__ as astropy_version
from astropy.io import fits
from packaging.version import Version

from astropop.file_collection import FitsFileGroup, list_fits_files
from astropop.framedata import FrameData
from astropop.testing import (assert_equal, assert_in, assert_is_instance, assert_is_none, assert_true)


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
        hdr = fits.Header(
            {'obstype': 'bias', 'exptime': 0.0001, 'observer': 'Galileo Galileo', 'object': 'bias', 'filter': ''})
        hdul = fits.HDUList([fits.PrimaryHDU(), fits.ImageHDU(np.ones((8, 8), dtype=np.int16), hdr, name='image')])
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
            warnings.simplefilter('ignore', category=fits.verify.VerifyWarning)
            hdr = fits.Header({
                'obstype': 'bias', 'exptime': 0.0001, 'observer': 'Galileo Galileo', 'object': 'bias', 'filter': '',
                'space key': 1, 'image': iname
            })
            hdu = fits.PrimaryHDU(np.ones((8, 8), dtype=np.int16), hdr)
            hdu.writeto(fname)
        files_list.append(str(fname))

    # create 10 flat V files
    for i in range(10):
        iname = f'flat_{i}_v.{extension}'
        fname = tmpdir / iname
        if fname.is_file():
            continue
        hdr = fits.Header({
            'obstype': 'flat', 'exptime': 10.0, 'observer': 'Galileo Galileo', 'object': 'flat', 'filter': 'V',
            'space key': 1, 'image': iname
        })
        hdu = fits.PrimaryHDU(np.ones((8, 8), dtype=np.int16), hdr)
        hdu.writeto(fname)
        files_list.append(str(fname))

    # create 10 object V files
    for i in range(10):
        iname = f'object_{i}_v.{extension}'
        fname = tmpdir / iname
        if fname.is_file():
            continue
        hdr = fits.Header({
            'obstype': 'science', 'exptime': 1.0, 'observer': 'Galileo Galileo', 'object': 'Moon', 'filter': 'V',
            'space key': 1, 'image': iname
        })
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
        fg = FitsFileGroup(location=tmpdir / 'fits_gz', compression=True)
        assert_is_instance(fg, FitsFileGroup)
        assert_equal(len(fg), 30)
        assert_equal(sorted(fg.files), sorted(flist['fits.gz']))

    def test_fg_create_filegroup_without_compression(self, tmpdir):
        tmpdir, flist = tmpdir
        fg = FitsFileGroup(location=tmpdir / 'fits', compression=False)
        assert_is_instance(fg, FitsFileGroup)
        assert_equal(len(fg), 30)
        assert_equal(sorted(fg.files), sorted(flist['fits']))

        # Default is False
        fg = FitsFileGroup(location=tmpdir / 'fits')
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
        with pytest.raises(ValueError, match='You can only specify either files or '
                           'location.'):
            _fg = FitsFileGroup(location=tmpdir / 'fits', files=flist['fits'])

    def test_update_rejects_files_and_location_without_changing_collection(self, tmp_path):
        filename = tmp_path / 'a.fits'
        fits.PrimaryHDU(np.ones((2, 2))).writeto(filename)
        group = FitsFileGroup(files=[filename])

        with pytest.raises(ValueError, match='either files or location'):
            group.update(files=[filename], location=tmp_path)
        assert_equal(group.files, [str(filename)])
        assert_equal(group['naxis1'], [2])

    def test_fg_creation_no_std_extension(self, tmpdir):
        tmpdir, flist = tmpdir
        fg = FitsFileGroup(location=tmpdir / 'fts')
        assert_is_instance(fg, FitsFileGroup)
        assert_equal(len(fg), 30)
        assert_equal(sorted(fg.files), sorted(flist['fts']))

        fg = FitsFileGroup(location=tmpdir / 'fit')
        assert_is_instance(fg, FitsFileGroup)
        assert_equal(len(fg), 30)
        assert_equal(sorted(fg.files), sorted(flist['fit']))

        fg = FitsFileGroup(location=tmpdir / 'fz')
        assert_is_instance(fg, FitsFileGroup)
        assert_equal(len(fg), 30)
        assert_equal(sorted(fg.files), sorted(flist['fz']))

    def test_fg_creation_glob_include_exclude(self, tmpdir):
        tmpdir, flist = tmpdir
        # only bias
        fg = FitsFileGroup(location=tmpdir / 'fits', glob_include='*bias*')
        assert_is_instance(fg, FitsFileGroup)
        assert_equal(len(fg), 10)
        assert_equal(sorted(fg.files), sorted(flist['fits'][:10]))

        # everything except bias
        fg = FitsFileGroup(location=tmpdir / 'fits', glob_exclude='*bias*')
        assert_is_instance(fg, FitsFileGroup)
        assert_equal(len(fg), 20)
        assert_equal(sorted(fg.files), sorted(flist['fits'][10:]))

    @pytest.mark.parametrize('hdu', [1, 'image'])
    def test_fg_creation_custom_hdu(self, tmpdir, hdu):
        tmpdir, flist = tmpdir
        fg = FitsFileGroup(location=str(tmpdir / 'custom_hdu'), ext=hdu)
        assert_is_instance(fg, FitsFileGroup)
        assert_equal(len(fg), 10)
        assert_equal(sorted(fg.files), sorted(flist['custom_hdu']))
        for k in ('object', 'exptime', 'observer', 'filter'):
            assert_in(k, fg.summary.colnames)
        for i in fg.summary:
            assert_equal(i['object'], 'bias')

    def test_fg_filtered_single_key(self, tmpdir):
        tmpdir, flist = tmpdir
        fg = FitsFileGroup(location=tmpdir / 'fits', compression=False)
        bias_files = flist['fits'][:10]
        flat_files = flist['fits'][10:20]
        sci_files = flist['fits'][20:]

        # object keyword
        fg_b = fg.filtered({'object': 'bias'})
        assert_equal(len(fg_b), 10)
        assert_equal(sorted(fg_b.files), sorted(bias_files))

        # filter keyword
        fg_v = fg.filtered({'filter': 'V'})
        assert_equal(len(fg_v), 20)
        assert_equal(sorted(fg_v.files), sorted(flat_files + sci_files))

        # Hierarch key with space
        fg_s = fg.filtered({'space key': 1})
        assert_equal(len(fg_s), 30)
        assert_equal(sorted(fg_s.files), sorted(bias_files + flat_files + sci_files))

    def test_fg_filtered_multiple_key(self, tmpdir):
        tmpdir, flist = tmpdir
        fg = FitsFileGroup(location=tmpdir / 'fits', compression=False)
        nfg = fg.filtered({'object': 'Moon', 'exptime': 1.0, 'image': 'object_4_v.fits'})
        assert_equal(len(nfg), 1)
        assert_equal(nfg.files, [flist['fits'][24]])

    def test_fg_filtered_empty(self, tmpdir):
        tmpdir, flist = tmpdir
        fg = FitsFileGroup(location=tmpdir / 'fits', compression=False)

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
        fg = FitsFileGroup(location=tmpdir / 'fits', compression=False)
        obj_column = fg['object']
        assert_equal(sorted(obj_column), sorted(['bias'] * 10 + ['flat'] * 10 + ['Moon'] * 10))

    def test_fg_getitem_single_file(self, tmpdir):
        tmpdir, flist = tmpdir
        fg = FitsFileGroup(location=tmpdir / 'fits', compression=False)
        row = fg[1]
        assert_is_instance(row, FitsFileGroup)
        assert_equal(len(row), 1)
        assert_equal(row.files, [flist['fits'][1]])

    def test_fg_getitem_slice(self, tmpdir):
        tmpdir, flist = tmpdir
        fg = FitsFileGroup(location=tmpdir / 'fits', compression=False)
        row = fg[2:5]
        assert_is_instance(row, FitsFileGroup)
        assert_equal(len(row), 3)
        assert_equal(row.files, flist['fits'][2:5])

    def test_fg_getitem_array_or_tuple(self, tmpdir):
        tmpdir, flist = tmpdir
        flist = flist['fits']
        files = [flist[2], flist[4]]
        fg = FitsFileGroup(location=tmpdir / 'fits', compression=False)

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
        fg = FitsFileGroup(location=tmpdir / 'fits', compression=False)
        row = fg[[]]
        assert_is_instance(row, FitsFileGroup)
        assert_equal(len(row), 0)
        assert_equal(row.files, [])

    def test_fg_getitem_keyerror(self, tmpdir):
        tmpdir, flist = tmpdir
        fg = FitsFileGroup(location=tmpdir / 'fits', compression=False)
        with pytest.raises(KeyError):
            fg['NonExistingKey']

    def test_fg_getitem_keyerror_type(self, tmpdir):
        tmpdir, flist = tmpdir
        fg = FitsFileGroup(location=tmpdir / 'fits', compression=False)
        with pytest.raises(KeyError):
            fg[1.0]

    def test_fg_setitem_str(self, tmpdir):
        tmpdir, flist = tmpdir
        fg = FitsFileGroup(location=tmpdir / 'fits', compression=False)
        fg.add_column('new_column')
        fg['new_column'] = ['test'] * len(fg)
        assert_equal(sorted(fg['new_column']), ['test'] * len(fg))

    def test_fg_setitem_tuple(self, tmpdir):
        tmpdir, flist = tmpdir
        fg = FitsFileGroup(location=tmpdir / 'fits', compression=False)
        fg.add_column('new_column', values=['test'] * len(fg))
        fg['new_column', -1] = 'test1'
        expect = ['test'] * len(fg)
        expect[-1] = 'test1'
        assert_equal(sorted(fg['new_column']), expect)

    def test_fg_group_by(self, tmpdir):
        tmpdir, flist = tmpdir
        fg = FitsFileGroup(location=tmpdir / 'fits', compression=False)
        for i in fg.group_by('object'):
            assert_is_instance(i, FitsFileGroup)
            assert_equal(len(i.values('object', unique=True)), 1)
            assert_in(i.values('object', unique=True)[0], ['bias', 'flat', 'Moon'])
            assert_equal(len(i), 10)

    def test_fg_group_by_used_id(self, tmpdir):
        tmpdir, flist = tmpdir
        fg = FitsFileGroup(location=tmpdir / 'fits', compression=False)
        fg.add_column('id', values=np.arange(len(fg)))
        for i in fg.group_by('object'):
            assert_is_instance(i, FitsFileGroup)
            assert_equal(len(i.values('object', unique=True)), 1)
            assert_in(i.values('object', unique=True)[0], ['bias', 'flat', 'Moon'])
            assert_equal(len(i), 10)

    def test_fg_remove_file_int(self, tmpdir):
        tmpdir, flist = tmpdir
        fg = FitsFileGroup(location=tmpdir / 'fits', compression=False)

        fg.remove_file(0)
        assert_equal(len(fg), 29)
        assert_equal(fg.files, flist['fits'][1:])

        fg.remove_file(-1)
        assert_equal(len(fg), 28)
        assert_equal(fg.files, flist['fits'][1:-1])

    def test_fg_remove_file_str(self, tmpdir):
        tmpdir, flist = tmpdir
        fg = FitsFileGroup(location=tmpdir / 'fits', compression=False)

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
        fg = FitsFileGroup(location=tmpdir / 'fits', compression=False)
        assert_equal(fg.keys, [
            '__file', 'simple', 'bitpix', 'naxis', 'naxis1', 'naxis2', 'obstype', 'exptime', 'observer', 'object',
            'filter', 'space key', 'image'
        ])


class Test_ListFitsFiles():

    def test_list_custom_extension(self, tmpdir):
        tmpdir, flist = tmpdir
        found_files = list_fits_files(tmpdir / 'custom', fits_extensions='.myfits')
        assert_equal(sorted(found_files), sorted(flist['myfits']))

        found_files = list_fits_files(tmpdir / 'custom', fits_extensions=['.myfits', '.otherfits'])
        assert_equal(sorted(found_files), sorted(flist['custom']))

    @pytest.mark.parametrize('ext', ['fits', 'fz', 'fit', 'fts'])
    def test_list_no_extension(self, tmpdir, ext):
        tmpdir, flist = tmpdir
        found_files = list_fits_files(tmpdir / f'{ext}')
        assert_equal(sorted(found_files), sorted(flist[ext]))

    def test_list_glob_include(self, tmpdir):
        tmpdir, flist = tmpdir
        found_files = list_fits_files(tmpdir / 'fits', glob_include='*bias*')
        # must find only bias
        assert_equal(sorted(found_files), sorted(flist['fits'][:10]))

    def test_list_glob_exclude(self, tmpdir):
        tmpdir, flist = tmpdir
        found_files = list_fits_files(tmpdir / 'fits', glob_exclude='*bias*')
        # find everything except bias
        assert_equal(sorted(found_files), sorted(flist['fits'][10:]))


class Test_FitsFileGroup_Paths():

    def test_fg_full_path_file(self, tmpdir):
        tmpdir, flist = tmpdir
        fg = FitsFileGroup(location=tmpdir / 'fits', compression=False)
        for i in range(len(fg)):
            assert_equal(fg.full_path(i), str(flist['fits'][i]))
        for f in fg.files:
            assert_equal(fg.full_path(f), str(f))

    def test_fg_full_path_file_cache(self, tmpdir):
        tmpdir, flist = tmpdir
        fg = FitsFileGroup(location=tmpdir / 'fits', compression=False, cache_table=tmpdir / 'fits' / 'headers.ecsv')

        for i in range(len(fg)):
            assert_equal(fg.full_path(i), str(flist['fits'][i]))
        for f in fg.files:
            assert_equal(fg.full_path(f), str(f))

        # but the files must be stored relativelly in the cached table
        for i in range(len(fg)):
            assert_equal(fg['__file'][i], os.path.relpath(flist['fits'][i], tmpdir / 'fits'))

    def test_fg_relative_path_file(self, tmpdir):
        # no cache means full paths
        tmpdir, flist = tmpdir
        fg = FitsFileGroup(location=tmpdir / 'fits', compression=False)
        for i in range(len(fg)):
            assert_equal(fg.relative_path(flist['fits'][i]), flist['fits'][i])

        for f in fg.files:
            assert_equal(fg.relative_path(f), f)

    def test_fg_relative_path_file_cache(self, tmpdir):
        # a cache means relative paths
        tmpdir, flist = tmpdir
        fg = FitsFileGroup(location=tmpdir / 'fits', compression=False, cache_table=tmpdir / 'fits' / 'headers.ecsv')
        for i in range(len(fg)):
            assert_equal(fg.relative_path(flist['fits'][i]), os.path.relpath(flist['fits'][i], tmpdir / 'fits'))

        for f in fg.files:
            assert_equal(fg.relative_path(f), os.path.relpath(f, tmpdir / 'fits'))


class Test_FitsFileGroup_Yielders:

    def test_fg_yield_files(self, tmpdir):
        tmpdir, flist = tmpdir
        fg = FitsFileGroup(location=tmpdir / 'fits', compression=False)
        for i, f in enumerate(fg.hdus()):
            with fits.open(flist['fits'][i]) as hdul:
                h = hdul[0]
                assert_is_instance(f, fits.PrimaryHDU)
                assert_equal(f.data, h.data)
                assert_equal(f.header, h.header)

    def test_fg_yield_headers(self, tmpdir):
        tmpdir, flist = tmpdir
        fg = FitsFileGroup(location=tmpdir / 'fits', compression=False)
        for i, h in enumerate(fg.headers()):
            assert_is_instance(h, fits.Header)
            assert_equal(h, fits.getheader(flist['fits'][i]))

    def test_fg_yield_data(self, tmpdir):
        tmpdir, flist = tmpdir
        fg = FitsFileGroup(location=tmpdir / 'fits', compression=False)
        for i, d in enumerate(fg.data()):
            assert_is_instance(d, np.ndarray)
            assert_equal(d, fits.getdata(flist['fits'][i]))

    def test_fg_yield_framedata(self, tmpdir):
        tmpdir, flist = tmpdir
        fg = FitsFileGroup(location=tmpdir / 'fits', compression=False)
        for i, d in enumerate(fg.framedata()):
            assert_is_instance(d, FrameData)
            frame = FrameData(fits.getdata(flist['fits'][i]), header=fits.getheader(flist['fits'][i]))
            assert_equal(d.data, frame.data)
            assert_equal(d.header, frame.header)

    def test_fg_yield_headers_disk_cache(self, tmp_path):
        f1 = tmp_path / 'a.fits'
        fits.PrimaryHDU(np.ones((2, 2))).writeto(f1)
        fg = FitsFileGroup(location=tmp_path, cache_table=tmp_path / 'index.ecsv')
        headers = list(fg.headers())
        assert_equal(len(headers), 1)
        assert_equal(headers[0]['NAXIS1'], 2)

    def test_fg_unknown_kwarg_and_copy_and_edge_cases(self, tmp_path, caplog):
        import copy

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

        fg.update()
        assert_equal(len(fg), 1)

    def test_fg_closes_fits_handles_and_validates_ret_type(self, tmp_path, monkeypatch):
        f1 = tmp_path / 'img1.fits'
        f2 = tmp_path / 'img2.fits'
        fits.PrimaryHDU(np.ones((3, 3), dtype=np.float32)).writeto(f1)
        fits.HDUList([fits.PrimaryHDU(),
                      fits.ImageHDU(np.full((3, 3), 2.0, dtype=np.float32), name='SCI', ver=2)]).writeto(f2)

        opened_hduls = []
        real_open = fits.open

        def tracking_open(*args, **kwargs):
            hdul = real_open(*args, **kwargs)
            opened_hduls.append(hdul)
            return hdul

        monkeypatch.setattr(fits, 'open', tracking_open)

        fg = FitsFileGroup(files=[f1], ext='PRIMARY')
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

        # Multiple glob_include patterns combine with logical OR and accept
        # generators
        found_inc = list_fits_files(bracket_dir, fits_extensions=(ext for ext in ('.fits', '.fts')),
                                    glob_include=(pat for pat in ('*bias*', '*sci*')))
        assert_equal(found_inc, sorted([str(b_file), str(s_file)]))

        # Multiple glob_exclude patterns and empty extensions
        found_exc = list_fits_files(bracket_dir, glob_exclude=['*bias*', '*flat*'])
        assert_equal(found_exc, [str(s_file)])
        assert_equal(list_fits_files(bracket_dir, fits_extensions=[]), [])

    def test_init_update_and_structured_metadata_roundtrip(self, tmp_path):
        cache_path = tmp_path / 'headers.ecsv'
        f1 = tmp_path / 'bias_1.myfits'
        f2 = tmp_path / 'flat_1.otherfits'
        for path, name in ((f1, 'bias'), (f2, 'flat')):
            fits.HDUList([
                fits.PrimaryHDU(),
                fits.ImageHDU(np.ones((2, 2)), header=fits.Header({'OBJECT': name}), name='SCI', ver=2)
            ]).writeto(path)

        fg = FitsFileGroup(location=tmp_path, ext=('SCI', 2), fits_ext=['.myfits', '.otherfits'],
                           glob_include=['*bias*', '*flat*'], glob_exclude='json:ignore*', cache_table=cache_path)
        assert_equal(len(fg), 2)
        del fg

        # Reopen without update=True keeps cached 2 rows even after adding a
        # 3rd file
        f3 = tmp_path / 'bias_2.myfits'
        fits.HDUList([
            fits.PrimaryHDU(),
            fits.ImageHDU(np.ones((2, 2)), header=fits.Header({'OBJECT': 'bias2'}), name='SCI', ver=2)
        ]).writeto(f3)

        reopened = FitsFileGroup(cache_table=cache_path, update=False)
        assert_equal(len(reopened), 2)
        assert_equal(reopened._ext, ('SCI', 2))
        del reopened

        refreshed = FitsFileGroup(cache_table=cache_path, update=True)
        assert_equal(len(refreshed), 3)
        assert_equal(len(list(refreshed.headers())), 3)
        del refreshed

        # NumPy integer extension selectors survive caching too.
        numeric_cache = tmp_path / 'numeric_ext.ecsv'
        fg_np_ext = FitsFileGroup(files=[f1], ext=np.int64(0), cache_table=numeric_cache)
        assert_equal(len(fg_np_ext), 1)
        assert_equal(FitsFileGroup(cache_table=numeric_cache)._ext, 0)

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

        # Disabling compression in update() must override stored
        # compression=True
        fg.update(compression=False)
        assert_equal(fg.files, [str(f_plain)])

        # Passing files=[...] to update() on a location-backed group must not
        # raise ValueError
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

        # Scalar booleans are rejected across indexing, full_path, and
        # remove_file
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

        # Path and np.integer removal work on in-memory table
        fg.remove_file(Path(f1))
        assert_equal(fg.files, [str(f2)])
        fg.remove_file(np.int64(0))
        assert_equal(len(fg), 0)

    def test_table_missing_headers_and_column_assignment(self, tmp_path):

        f1 = tmp_path / 'a.fits'
        f2 = tmp_path / 'b.fits'
        f3 = tmp_path / 'c.fits'
        fits.PrimaryHDU(np.ones((2, 2)), header=fits.Header({'OBJECT': 'star1', 'OPTKEY': 'keep'})).writeto(f1)
        fits.PrimaryHDU(np.ones((2, 2)), header=fits.Header({'OBJECT': 'star2'})).writeto(f2)
        fits.PrimaryHDU(np.ones((2, 2)), header=fits.Header({'OBJECT': 'star3', 'OPTKEY': 'keep'})).writeto(f3)

        fg = FitsFileGroup(files=[f1, f2, f3])

        # Empty filtered summary retains colnames, 0 rows
        empty_sub = fg.filtered({'object': 'missing'})
        assert_equal(len(empty_sub.summary), 0)
        assert_in('object', empty_sub.summary.colnames)

        # Missing header values can be selected explicitly with None.
        null_sub = fg.filtered({'optkey': None})
        assert_equal(null_sub.files, [str(f2)])

        # Remove first row then filter & re-index in non-monotonic order
        fg.remove_file(0)
        assert_equal(fg.filtered({'object': 'star3'}).files, [str(f3)])
        reordered = fg[[1, 0]]
        assert_equal(reordered.files, [str(f3), str(f2)])

        # Assigning a new column directly creates and populates it; existing
        # errors propagate
        fg['direct_col'] = [np.bool_(True), np.bool_(False)]
        assert_equal(fg['direct_col'], [True, False])
        with pytest.raises(ValueError, match='already exists'):
            fg.add_column('direct_col')
        with pytest.raises(ValueError, match='same length'):
            fg.add_column('bad_len', values=[1])
        with pytest.raises(ValueError, match='same length'):
            fg['direct_col'] = [True]
        with pytest.raises(KeyError):
            fg['direct_col', True] = 1
        with pytest.raises(IndexError):
            fg.remove_file(99)


class Test_FitsFileGroup_Cache:

    def test_cache_roundtrip_and_mutations(self, tmp_path, monkeypatch):
        from astropy.table import Table

        cache = tmp_path / 'headers.ecsv'
        first = tmp_path / 'a.fits'
        second = tmp_path / 'b.fits'
        fits.PrimaryHDU(np.ones((2, 2)), header=fits.Header({'OBJECT': 'a', 'EMPTY': ''})).writeto(first)
        fits.PrimaryHDU(np.ones((2, 2)), header=fits.Header({'OBJECT': 'longer name', 'ADDED': 4})).writeto(second)
        group = FitsFileGroup(files=[first], cache_table=cache)
        assert_is_instance(group._table, Table)
        assert_equal(Table.read(cache, format='ascii.ecsv')['object'].tolist(), ['a'])

        group.add_file(second)
        group.add_column('reviewed', [True, False])
        group['object', 0] = 'a much longer name'
        group['reviewed', 1] = True
        group.add_column('unmeasured')

        # Loading a cache uses only the table, even when FITS reads would fail.
        with monkeypatch.context() as patch:

            def unexpected_read(*args, **kwargs):
                raise AssertionError('Cached collection reread FITS headers')

            patch.setattr(fits, 'open', unexpected_read)
            patch.setattr(fits.Header, 'fromfile', unexpected_read)
            reopened = FitsFileGroup(cache_table=cache)
        assert_equal(reopened.files, [str(first), str(second)])
        assert_equal(reopened['object'], ['a much longer name', 'longer name'])
        assert_equal(reopened['reviewed'], [True, True])
        assert_equal(reopened['empty'], ['', None])
        assert_equal(reopened['added'], [None, 4])
        assert_equal(reopened['unmeasured'], [None, None])
        assert_equal(reopened.filtered({'ADDED': None}).files, [str(first)])

        # Summary copies can be edited without changing the group or its cache.
        summary = reopened.summary
        summary['object'][0] = 'changed'
        assert_equal(reopened['object'][0], 'a much longer name')
        reopened.remove_file(first)
        assert_equal(FitsFileGroup(cache_table=cache).files, [str(second)])
        reopened.remove_file(0)
        assert_equal(len(FitsFileGroup(cache_table=cache)), 0)

    def test_empty_cache_and_later_additions(self, tmp_path):
        cache = tmp_path / 'empty.ecsv'
        group = FitsFileGroup(cache_table=cache)
        assert_equal(group.files, [])
        group.update()
        assert_equal(FitsFileGroup(cache_table=cache).files, [])
        assert_equal(FitsFileGroup(cache_table=cache).keys, ['__file'])
        filename = tmp_path / 'image.fits'
        fits.PrimaryHDU(np.ones((2, 2))).writeto(filename)
        group.add_file(filename)
        assert_equal(FitsFileGroup(cache_table=cache).files, [str(filename)])

    def test_selections_never_overwrite_parent_cache(self, tmp_path):
        import copy

        cache = tmp_path / 'headers.ecsv'
        paths = [tmp_path / 'a.fits', tmp_path / 'b.fits']
        for filename, band in zip(paths, ['R', 'B']):
            fits.PrimaryHDU(np.ones((2, 2)), header=fits.Header({'FILTER': band})).writeto(filename)
        group = FitsFileGroup(files=paths, cache_table=cache)
        subsets = [copy.copy(group), group[:1], group.filtered({'filter': 'R'}), next(group.group_by('filter'))]
        for subset in subsets:
            subset.add_column('local', [True] * len(subset))
            subset.remove_file(0)
            subset.update(files=[paths[1]])
            assert_equal(subset.files, [str(paths[1])])
            assert_equal(FitsFileGroup(cache_table=cache).files, [str(p) for p in paths])
            assert 'local' not in group.keys

    def test_cache_and_observations_can_move_together(self, tmp_path):
        import shutil

        original = tmp_path / 'original'
        original.mkdir()
        filename = original / 'a.fits'
        fits.PrimaryHDU(np.ones((2, 2))).writeto(filename)
        FitsFileGroup(location=original, cache_table=original / 'headers.ecsv')
        relocated = tmp_path / 'relocated'
        shutil.move(original, relocated)
        group = FitsFileGroup(cache_table=relocated / 'headers.ecsv')
        assert_equal(group.files, [str(relocated / 'a.fits')])
        group.update()
        assert_equal(len(group), 1)
        assert_equal(len(list(group.headers())), 1)

    def test_scan_settings_saved_after_update(self, tmp_path):
        first = tmp_path / 'first'
        second = tmp_path / 'second'
        first.mkdir()
        second.mkdir()
        for directory in (first, second):
            fits.PrimaryHDU(np.ones((2, 2))).writeto(directory / 'a.fits')
            fits.PrimaryHDU(np.ones((2, 2))).writeto(directory / 'b.fits.gz')
        cache = tmp_path / 'headers.ecsv'
        group = FitsFileGroup(location=first, compression=True, cache_table=cache)
        group.update(location=second, compression=False)
        reopened = FitsFileGroup(cache_table=cache, update=True)
        assert_equal(reopened.files, [str(second / 'a.fits')])

    def test_cache_validation_and_removed_database_argument(self, tmp_path):
        from astropy.table import Table

        cache = tmp_path / 'invalid.ecsv'
        Table({'object': ['star']}).write(cache, format='ascii.ecsv')
        with pytest.raises(ValueError, match='__file'):
            FitsFileGroup(cache_table=cache)
        with pytest.raises(ValueError, match='Unknown parameter: database'):
            FitsFileGroup(database='old.db')
        with pytest.raises(ValueError, match='either files or location'):
            FitsFileGroup(files=[], location=tmp_path, cache_table=cache)


class Test_FitsFileGroup_Parallel:

    @pytest.mark.parametrize('workers', [1, 3])
    @pytest.mark.parametrize('ext', [0, ('SCI', 2)])
    def test_compressed_headers_keep_order_and_skip_failures(self, tmp_path, caplog, workers, ext):
        paths = [tmp_path / f'image_{i}.fts.bz2' for i in range(3)]
        for i, path in enumerate(paths):
            header = fits.Header({'OBJECT': f'star{i}'})
            if i:
                header['FILTER'] = 'R'
            fits.HDUList([fits.PrimaryHDU(np.ones((3, 3)), header=header),
                          fits.ImageHDU(np.ones((3, 3)), header=header, name='SCI', ver=2)]).writeto(path)
        bad = tmp_path / 'bad.fts.bz2'
        bad.write_bytes(b'not compressed FITS')
        files = [paths[2], bad, paths[0], paths[1]]
        sequential = FitsFileGroup(files=files, ext=ext, cache_table=tmp_path / 'sequential.ecsv')
        caplog.clear()

        cache = tmp_path / 'parallel.ecsv'
        with caplog.at_level('ERROR', logger='astropop'):
            group = FitsFileGroup(files=files, ext=ext, workers=workers, show_progress_bar=True, cache_table=cache)
        assert_equal(group.files, [str(paths[i]) for i in [2, 0, 1]])
        assert_equal(group.summary.as_array(), sequential.summary.as_array())
        assert_in(str(bad), caplog.text)
        assert_equal(FitsFileGroup(cache_table=cache).summary.as_array(), group.summary.as_array())
        group.update()
        assert_equal(group.files, sequential.files)

    def test_reads_overlap_and_cache_is_written_after_completion(self, tmp_path, monkeypatch):
        import threading
        from contextlib import contextmanager

        files = [tmp_path / f'image_{i}.fits' for i in range(3)]
        for i, filename in enumerate(files):
            fits.HDUList([fits.PrimaryHDU(),
                          fits.ImageHDU(np.ones((2, 2)), header=fits.Header({'SEQ': i}))]).writeto(filename)
        cache = tmp_path / 'headers.ecsv'
        barrier = threading.Barrier(3)
        last_finished = threading.Event()
        threads = set()
        handles = []
        lock = threading.Lock()
        real_open = fits.open

        @contextmanager
        def overlapping_open(filename, *args, **kwargs):
            with real_open(filename, *args, **kwargs) as hdul:
                with lock:
                    threads.add(threading.get_ident())
                    handles.append(hdul)
                barrier.wait(timeout=10)
                # Force the last file to finish before the first one. Result
                # order must still follow the supplied list, not completion.
                if filename == files[0]:
                    assert last_finished.wait(timeout=10)
                assert not cache.exists()
                yield hdul
                if filename == files[-1]:
                    last_finished.set()

        monkeypatch.setattr(fits, 'open', overlapping_open)
        group = FitsFileGroup(files=files, ext=1, workers=3, cache_table=cache)
        assert_equal(len(threads), 3)
        assert threading.get_ident() not in threads
        assert_equal(group['seq'], [0, 1, 2])
        assert_equal(FitsFileGroup(cache_table=cache)['seq'], [0, 1, 2])
        for handle in handles:
            assert handle._file is None or handle._file.closed

    @pytest.mark.parametrize('workers,error', [(0, ValueError), (-2, ValueError), (True, TypeError),
                                               (False, TypeError), (np.bool_(True), TypeError),
                                               (1.5, TypeError), ('4', TypeError)])
    def test_invalid_workers_rejected_before_modifying_cache(self, tmp_path, workers, error):
        with pytest.raises(error, match='workers must be a positive integer'):
            FitsFileGroup(workers=workers)
        cache = tmp_path / 'empty.ecsv'
        group = FitsFileGroup(cache_table=cache)
        original = cache.read_bytes()
        with pytest.raises(error, match='workers must be a positive integer'):
            group.update(workers=workers)
        assert_equal(cache.read_bytes(), original)
        assert_equal(group.files, [])

    def test_update_worker_override_and_copies(self, tmp_path, monkeypatch):
        import copy
        import threading

        filename = tmp_path / 'image.fits'
        fits.HDUList([fits.PrimaryHDU(), fits.ImageHDU(np.ones((2, 2)))]).writeto(filename)
        real_open = fits.open
        reader_threads = []
        main_thread = threading.get_ident()

        def tracking_open(*args, **kwargs):
            reader_threads.append(threading.get_ident())
            return real_open(*args, **kwargs)

        monkeypatch.setattr(fits, 'open', tracking_open)
        cache = tmp_path / 'headers.ecsv'
        group = FitsFileGroup(files=[filename], ext=1, cache_table=cache)
        assert_equal(reader_threads[-1], main_thread)
        group.update(workers=np.int64(2))
        assert reader_threads[-1] != main_thread
        group.update()
        assert reader_threads[-1] != main_thread
        copied = copy.copy(group)
        copied.update()
        assert reader_threads[-1] != main_thread
        # Reopening a cache uses the requested execution settings, rather
        # than persisting the worker count used to build it.
        reopened = FitsFileGroup(cache_table=cache)
        reopened.update()
        assert_equal(reader_threads[-1], main_thread)
        group.update(workers=1)
        assert_equal(reader_threads[-1], main_thread)
        assert_equal(group.files, [str(filename)])

    def test_parallel_empty_scan(self):
        group = FitsFileGroup(workers=3)
        group.update()
        assert_equal(group.files, [])


class Test_FitsFileGroup_StreamedHeaders:

    @staticmethod
    def _write_compressed(filename, data, compression):
        import bz2
        import gzip
        import lzma
        import zipfile

        encoders = {'plain': bytes, 'gz': gzip.compress, 'bz2': bz2.compress, 'xz': lzma.compress}
        if compression == 'zip':
            with zipfile.ZipFile(filename, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
                archive.writestr('image.fits', data)
        else:
            filename.write_bytes(encoders[compression](data))

    @pytest.mark.parametrize('compression', ['plain', 'gz', 'bz2', 'xz', 'zip'])
    @pytest.mark.parametrize('workers', [1, 3])
    def test_primary_headers_stream_without_loading_hdus(self, tmp_path, monkeypatch, compression, workers):
        import io

        header = fits.Header({'OBJECT': 'streamed', 'LONGSTR': 'long value ' * 40})
        for i in range(100):
            header[f'KEY{i:03d}'] = i
        header['HIERARCH detector field'] = 'C1'
        header['HISTORY'] = 'not a summary column'
        header['COMMENT'] = 'not a summary column'
        buffer = io.BytesIO()
        fits.PrimaryHDU(np.ones((512, 512), dtype=np.int16), header=header).writeto(buffer)
        payload = buffer.getvalue()
        expected = fits.getheader(io.BytesIO(payload))
        files = [tmp_path / f'image_{i}.fits' for i in range(3)]
        # Compression is detected from content, even without a codec suffix.
        for filename in files:
            self._write_compressed(filename, payload, compression)
        streams = []
        positions = []
        real_fromfile = fits.Header.fromfile

        def tracking_fromfile(stream, *args, **kwargs):
            result = real_fromfile(stream, *args, **kwargs)
            streams.append(stream)
            positions.append(stream.tell())
            return result

        def unexpected_hdu_read(*args, **kwargs):
            raise AssertionError('Primary-header scan loaded an HDU')

        monkeypatch.setattr(fits.Header, 'fromfile', staticmethod(tracking_fromfile))
        monkeypatch.setattr(fits, 'open', unexpected_hdu_read)
        cache = tmp_path / 'headers.ecsv'
        group = FitsFileGroup(files=files, workers=workers, cache_table=cache)
        assert_equal(group.files, [str(f) for f in files])
        assert_equal(group['longstr'], [expected['LONGSTR']] * 3)
        assert_equal(group['detector field'], ['C1'] * 3)
        assert_equal(group['key099'], [99] * 3)
        assert 'history' not in group.keys
        assert 'comment' not in group.keys
        assert_equal(positions, [len(expected.tostring())] * 3)
        assert_equal(len(streams), 3)
        assert all(stream.closed for stream in streams)
        assert_equal(FitsFileGroup(cache_table=cache)['object'], ['streamed'] * 3)

    # Only the delegated fits.open path needs 7.1 for xz (Astropy #17968).
    # Primary-header xz streaming above also runs against Astropy 7.0.
    @pytest.mark.parametrize('compression', [
        'plain', 'gz', 'bz2',
        pytest.param('xz', marks=pytest.mark.skipif(Version(astropy_version).release < (7, 1),
                                                    reason='xz HDU selection requires Astropy >= 7.1')),
        'zip'
    ])
    @pytest.mark.parametrize('ext', [1, 'SCI', ('SCI', 2), -1])
    def test_other_extensions_keep_astropy_selection(self, tmp_path, compression, ext):
        import io

        buffer = io.BytesIO()
        fits.HDUList([fits.PrimaryHDU(),
                      fits.ImageHDU(np.ones((3, 3)), header=fits.Header({'OBJECT': 'science'}),
                                    name='SCI', ver=2)]).writeto(buffer)
        filename = tmp_path / 'multi.fits'
        self._write_compressed(filename, buffer.getvalue(), compression)
        group = FitsFileGroup(files=[filename], ext=ext, workers=2)
        assert_equal(group.files, [str(filename)])
        assert_equal(group['object'], ['science'])
        assert_equal(group['naxis1'], [3])

    def test_primary_header_parser_failure_uses_astropy_fallback(self, tmp_path, monkeypatch):
        filename = tmp_path / 'image.fits'
        fits.PrimaryHDU(np.ones((2, 2)), header=fits.Header({'OBJECT': 'fallback'})).writeto(filename)

        real_fromfile = fits.Header.fromfile
        first_call = True

        def unavailable_stream_parser(*args, **kwargs):
            nonlocal first_call
            if first_call:
                first_call = False
                raise OSError('Header needs full Astropy parsing')
            return real_fromfile(*args, **kwargs)

        monkeypatch.setattr(fits.Header, 'fromfile', staticmethod(unavailable_stream_parser))
        group = FitsFileGroup(files=[filename])
        assert_equal(group['object'], ['fallback'])
        assert_equal(group['naxis1'], [2])

    @pytest.mark.parametrize('header', [fits.Header(), fits.Header({'OBJECT': 'not FITS'})])
    def test_non_primary_header_is_rejected_by_astropy(self, tmp_path, caplog, header):
        filename = tmp_path / 'invalid.fits'
        filename.write_bytes(header.tostring().encode('ascii'))
        with caplog.at_level('ERROR', logger='astropop'):
            group = FitsFileGroup(files=[filename])
        assert_equal(group.files, [])
        assert_in(str(filename), caplog.text)

    @pytest.mark.parametrize('members', [0, 2])
    def test_zip_requires_one_member(self, tmp_path, caplog, members):
        import io
        import zipfile

        buffer = io.BytesIO()
        fits.PrimaryHDU(np.ones((2, 2))).writeto(buffer)
        filename = tmp_path / 'archive.fits.zip'
        with zipfile.ZipFile(filename, 'w') as archive:
            for i in range(members):
                archive.writestr(f'image_{i}.fits', buffer.getvalue())
        with caplog.at_level('ERROR', logger='astropop'):
            group = FitsFileGroup(files=[filename])
        assert_equal(group.files, [])
        assert_in(str(filename), caplog.text)

    def test_unix_compress_primary_header(self, tmp_path, monkeypatch):
        from pathlib import Path
        import shutil
        from astropy.utils import data

        pytest.importorskip('uncompresspy')
        if not getattr(data, 'HAS_UNCOMPRESSPY', False):
            pytest.skip('Installed Astropy does not support Unix compress')
        filename = tmp_path / 'image.fits.Z'
        shutil.copyfile(Path(__file__).parent / 'data' / 'compressed_headers' / 'lzw.fits.Z', filename)
        expected = fits.getheader(filename)

        def unexpected_hdu_read(*args, **kwargs):
            raise AssertionError('LZW primary-header scan loaded an HDU')

        monkeypatch.setattr(fits, 'open', unexpected_hdu_read)
        group = FitsFileGroup(files=[filename])
        assert_equal(group.files, [str(filename)])
        assert_equal(group['naxis1'], [expected['NAXIS1']])
        assert_equal(group['bitpix'], [expected['BITPIX']])

    def test_tile_compression_retains_image_extension_header(self, tmp_path):
        filename = tmp_path / 'image.fits.fz'
        hdu = fits.CompImageHDU(np.ones((8, 8), dtype=np.int16), header=fits.Header({'OBJECT': 'tiled'}))
        hdu.writeto(filename)
        primary = FitsFileGroup(files=[filename])
        image = FitsFileGroup(files=[filename], ext=1)
        assert_equal(primary['naxis'], [0])
        assert_equal(image['naxis1'], [8])
        assert_equal(image['object'], ['tiled'])

    def test_compressed_scan_discovers_xz_files(self, tmp_path):
        import io

        buffer = io.BytesIO()
        fits.PrimaryHDU(np.ones((2, 2)), header=fits.Header({'OBJECT': 'xz scan'})).writeto(buffer)
        filename = tmp_path / 'image.fts.xz'
        self._write_compressed(filename, buffer.getvalue(), 'xz')
        group = FitsFileGroup(location=tmp_path, compression=True)
        assert_equal(group.files, [str(filename)])
        assert_equal(group['object'], ['xz scan'])

    def test_zip_member_with_invalid_fits_header(self, tmp_path, caplog):
        import zipfile

        filename = tmp_path / 'invalid.fits.zip'
        with zipfile.ZipFile(filename, 'w') as archive:
            archive.writestr('invalid.fits', b'not a FITS header')
        with caplog.at_level('ERROR', logger='astropop'):
            group = FitsFileGroup(files=[filename])
        assert_equal(group.files, [])
        assert_in(str(filename), caplog.text)
