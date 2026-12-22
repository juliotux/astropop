# Licensed under a 3-clause BSD style license - see LICENSE.rst
# flake8: noqa: F403, F405

import warnings

import pytest
import numpy as np
from astropop.image.register import AsterismRegister, DelaunayRegister, \
                                    SmallOffsetRegister, SourceMatchingRegister, \
                                    CrossCorrelationRegister, \
                                    register_framedata_list, \
                                    compute_shift_list
from astropop.framedata import FrameData, PixelMaskFlags
from astropop.photometry import segfind
from astropop.testing import *

from .test_detection import gen_position_flux, gen_image


def gen_positions_transformed(x, y, flux, dx, dy, limits,
                              rotation=None, rotation_center=None):
    """Generate translated positions."""
    x, y = x+dx, y+dy

    if rotation is not None:
        rotation_center = rotation_center or np.array(limits)/2
        cx, cy = rotation_center
        theta = np.deg2rad(rotation)
        nx = cx + (x-cx)*np.cos(theta) - (y-cy)*np.sin(theta)
        ny = cy + (x-cx)*np.sin(theta) + (y-cy)*np.cos(theta)
        x, y = nx, ny

    # ensure all positions are inside the image
    mask = x >= 0
    mask &= x <= limits[0]
    mask &= y >= 0
    mask &= y <= limits[1]
    where = np.where(mask)

    return x[where], y[where], flux[where]


class Test_AsterismRegister:
    @pytest.mark.parametrize('shift', [(25, 32), (-12, 5), (23.42, 12.43)])
    @pytest.mark.parametrize('detection_function', ['segfind', segfind],
                             ids=['named', 'callable'])
    def test_compute_transform_translation(self, shift, detection_function):
        size = (1024, 1024)
        sky = 800
        n = 100
        rdnoise = 5
        x, y, f = gen_position_flux(np.array(size)+80, n, 1e4, 4e6)
        x -= 40
        y -= 40
        sx, sy = shift

        x1, y1, flux1 = gen_positions_transformed(x, y, f, 0, 0, size)
        im1 = gen_image(size, x1, y1, flux1,
                        sky, rdnoise, sigma=2)

        x2, y2, flux2 = gen_positions_transformed(x, y, f, sx, sy, size)
        im2 = gen_image(size, x2, y2, flux2,
                        sky, rdnoise, sigma=2)

        ar = AsterismRegister(detection_function=detection_function)
        tform = ar._compute_transform(im1, im2)

        assert_almost_equal(tform.translation, shift, decimal=1)
        assert_almost_equal(tform.rotation, 0, decimal=3)
        assert_almost_equal(tform.scale, 1, decimal=4)

    def test_compute_transform_rotation(self):
        size = (1024, 1024)
        sky = 800
        n = 300
        rdnoise = 5
        x, y, f = gen_position_flux(2*np.array(size), n, 1e4, 4e6)
        x -= 500
        y -= 500

        x1, y1, flux1 = gen_positions_transformed(x, y, f, 0, 0, size)
        im1 = gen_image(size, x1, y1, flux1,
                        sky, rdnoise, sigma=2)

        x2, y2, flux2 = gen_positions_transformed(x, y, f, 0, 0, size,
                                                  rotation=35.2)
        im2 = gen_image(size, x2, y2, flux2,
                        sky, rdnoise, sigma=2)

        ar = AsterismRegister()
        tform = ar._compute_transform(im1, im2)

        assert_almost_equal(tform.rotation, np.deg2rad(35.2), decimal=3)
        # the translation is needed due to the form skimage handles rotation
        assert_almost_equal(tform.translation, [388.7, -201.5], decimal=0)
        assert_almost_equal(tform.scale, 1, decimal=4)


class Test_SourceMatchingRegister:
    _stars = np.array([[33., 41.], [98., 31.], [145., 56.], [65., 60.],
                       [29., 86.], [93., 100.], [153., 94.], [123., 74.]])

    def _image(self, dx=0, dy=0, seed=0, extra=None):
        xy = self._stars + [dx, dy]
        flux = np.linspace(1e4, 5e4, len(xy))
        if extra is not None:
            xy = np.vstack((xy, extra))
            flux = np.append(flux, 1e6)
        pixels = gen_image((192, 128), *xy.T, flux, sky=100, rdnoise=1, sigma=1.5, skip_poisson=True)
        return np.random.default_rng(seed).poisson(pixels)

    @pytest.mark.parametrize('cls', [SourceMatchingRegister, SmallOffsetRegister])
    def test_fractional_drift(self, cls):
        # The brightest star leaves the field. A different star is close
        # enough to pass the coarse search but has an inconsistent offset.
        reference = self._image(extra=[60, 91])
        moving = self._image(2.35, -1.75, seed=1, extra=[66, 89])
        reg = cls()
        aligned, mask, transform = reg.register_image(reference, moving)
        np.testing.assert_allclose(transform.translation, [2.35, -1.75], atol=0.03)
        np.testing.assert_array_equal(transform.params[:2, :2], np.eye(2))
        assert mask[:, -1].all() and mask[0].all()
        # Independently check the resampled peak of the brightest common star.
        peak = np.unravel_index(aligned[69:80, 118:129].argmax(), (11, 11))
        assert peak == (5, 5)

    @pytest.mark.parametrize('cls', [AsterismRegister, SourceMatchingRegister, SmallOffsetRegister])
    def test_masked_bright_source(self, cls):
        reference = self._image(extra=[62, 96])
        moving = self._image(-3, 2, seed=1, extra=[62, 96])
        mask = np.zeros_like(reference, dtype=bool)
        mask[87:105, 53:71] = True
        # A stationary bright artifact would take one of only three slots.
        reg = cls(max_control_points=3)
        transform = reg.compute_transform(reference, moving, mask, mask)
        np.testing.assert_allclose(transform.translation, [-3, 2], atol=0.08)

    def test_list_with_window(self):
        frames = [FrameData(self._image(dx, dy, seed=i), uncertainty=2)
                  for i, (dx, dy) in enumerate([(-3, 2), (0, 0), (4, -1)])]
        for frame in frames:
            # The bright, stationary pattern outside the window must be ignored.
            frame.data[3:8, 10:170:20] = 100000
        window = (slice(16, 120), slice(10, 180))
        shifts = compute_shift_list(frames, 'source-matching', ref_image=1, window=window, progressive=True)
        np.testing.assert_allclose(shifts, [[-3, 2], [0, 0], [4, -1]], atol=0.03)
        registered = register_framedata_list(frames, 'source-matching', ref_image=1, window=window)
        for frame, shift in zip(registered, shifts):
            assert frame.shape == (128, 192)
            assert frame.meta['astropop registration'] == 'source-matching'
            assert frame.meta['astropop registration_rot'] == 0
            assert frame.uncertainty[65, 90] == pytest.approx(2.)
            for axis, value in zip('xy', shift):
                assert frame.meta[f'astropop registration_shift_{axis}'] == pytest.approx(value)

    @pytest.mark.parametrize('cls', [AsterismRegister, SourceMatchingRegister])
    def test_unrelated_fields(self, cls):
        # A few nearby stars can coincide by chance in crowded fields.
        rng = np.random.default_rng(42)
        positions = rng.uniform(10, 182, (2, 50, 2))
        flux = np.linspace(1e4, 5e4, 50)
        images = [gen_image((192, 192), *xy.T, flux, sky=100, rdnoise=1, sigma=1.5) for xy in positions]
        with pytest.raises(RuntimeError):
            cls().compute_transform(*images)

    def test_scale_change(self):
        # The same stars are present, but their offsets disagree across the field.
        positions = [self._stars, self._stars * 0.89 + [6, 7]]
        flux = np.linspace(1e4, 5e4, len(self._stars))
        images = [gen_image((192, 192), *xy.T, flux, sky=100, rdnoise=1, sigma=1.5) for xy in positions]
        with pytest.raises(RuntimeError, match='consistent source offsets'):
            SourceMatchingRegister().compute_transform(*images)
        model = AsterismRegister().compute_transform(*images)
        np.testing.assert_allclose(model(positions[0]), positions[1], atol=0.08)

    def test_custom_detector(self):
        # Detector outputs need neither matching flux order nor common IDs.
        def detect(image, threshold, bkg, rms, *, offset):
            xy = self._stars.copy()
            if image is moving:
                xy = xy[::-1] + offset
            return dict(x=xy[:, 0], y=xy[:, 1], flux=np.arange(len(xy)))

        reference = self._image()
        moving = self._image(1, 1)
        reg = SourceMatchingRegister(detection_function=detect, offset=[-1.25, 0.5])
        model = reg.compute_transform(reference, moving)
        np.testing.assert_allclose(model.translation, [-1.25, 0.5])

    def test_too_few_stars(self):
        frames = [FrameData(self._image()), FrameData(self._image(3, 2))]
        window = (slice(10, 54), slice(10, 110))
        with pytest.raises(ValueError, match='Not enough points'):
            compute_shift_list(frames, 'source-matching', window=window)
        aligned = register_framedata_list(frames, 'source-matching', window=window, skip_failure=True)
        assert aligned[1].meta['astropop registration'] == 'failed'
        assert aligned[1].mask.all()


class Test_CrossCorrelationRegister:
    @pytest.mark.parametrize('shift', [(25, 32), (-12, 5), (23.42, 12.43)])
    def test_compute_transform(self, shift):
        size = (1024, 1024)
        sky = 800
        n = 60
        rdnoise = 5
        x, y, f = gen_position_flux(np.array(size)+80, n, 1e4, 4e6)
        x -= 40
        y -= 40
        sx, sy = shift

        x1, y1, flux1 = gen_positions_transformed(x, y, f, 0, 0, size)
        im1 = gen_image(size, x1, y1, flux1,
                        sky, rdnoise, sigma=2)

        x2, y2, flux2 = gen_positions_transformed(x, y, f, sx, sy, size)
        im2 = gen_image(size, x2, y2, flux2,
                        sky, rdnoise, sigma=2)

        ccr = CrossCorrelationRegister(upsample_factor=10)
        tform = ccr._compute_transform(im1, im2)

        assert_almost_equal(tform.translation, shift, decimal=1)
        assert_almost_equal(tform.rotation, 0, decimal=3)
        assert_almost_equal(tform.scale, 1, decimal=4)


class Test_Registration:
    @pytest.mark.parametrize('cval,fill', [(0, 0),
                                           ('median', 1.0),
                                           ('mean', 1.51)])
    def test_register_image(self, cval, fill):
        im1 = [[1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
               [1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
               [1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
               [1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
               [1, 1, 2, 2, 2, 1, 1, 1, 1, 1],
               [1, 2, 4, 6, 4, 2, 1, 1, 1, 1],
               [1, 2, 6, 8, 6, 2, 1, 1, 1, 1],
               [1, 2, 4, 6, 4, 2, 1, 1, 1, 1],
               [1, 1, 2, 2, 2, 1, 1, 1, 1, 1],
               [1, 1, 1, 1, 1, 1, 1, 1, 1, 1]]

        im2 = [[1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
               [1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
               [1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
               [1, 1, 1, 1, 2, 2, 2, 1, 1, 1],
               [1, 1, 1, 2, 4, 6, 4, 2, 1, 1],
               [1, 1, 1, 2, 6, 8, 6, 2, 1, 1],
               [1, 1, 1, 2, 4, 6, 4, 2, 1, 1],
               [1, 1, 1, 1, 2, 2, 2, 1, 1, 1],
               [1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
               [1, 1, 1, 1, 1, 1, 1, 1, 1, 1]]

        expect = np.array(im1, dtype='f8')
        expect[0, :] = fill
        expect[:, -2:] = fill

        mask = np.zeros_like(im2, dtype=bool)
        mask[0, :] = 1
        mask[:, -2:] = 1

        ar = CrossCorrelationRegister()
        im_reg, mask_reg, tform = ar.register_image(np.array(im1), np.array(im2),
                                                    cval=cval)

        assert_equal(im_reg, expect)
        assert_equal(mask_reg, mask)
        assert_equal(tform.translation, [2, -1])

    @pytest.mark.parametrize('inplace', [True, False])
    @pytest.mark.parametrize('cval,fill', [(0, 0),
                                           ('median', 1.0),
                                           ('mean', 1.51)])
    def test_register_framedata(self, inplace, cval, fill):
        im1 = [[1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
               [1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
               [1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
               [1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
               [1, 1, 2, 2, 2, 1, 1, 1, 1, 1],
               [1, 2, 4, 6, 4, 2, 1, 1, 1, 1],
               [1, 2, 6, 8, 6, 2, 1, 1, 1, 1],
               [1, 2, 4, 6, 4, 2, 1, 1, 1, 1],
               [1, 1, 2, 2, 2, 1, 1, 1, 1, 1],
               [1, 1, 1, 1, 1, 1, 1, 1, 1, 1]]

        im2 = [[1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
               [1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
               [1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
               [1, 1, 1, 1, 2, 2, 2, 1, 1, 1],
               [1, 1, 1, 2, 4, 6, 4, 2, 1, 1],
               [1, 1, 1, 2, 6, 8, 6, 2, 1, 1],
               [1, 1, 1, 2, 4, 6, 4, 2, 1, 1],
               [1, 1, 1, 1, 2, 2, 2, 1, 1, 1],
               [1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
               [1, 1, 1, 1, 1, 1, 1, 1, 1, 1]]

        expect = np.array(im1, dtype='f8')
        expect[0, :] = fill
        expect[:, -2:] = fill

        mask = np.zeros_like(im2, dtype=bool)
        mask[0, :] = 1
        mask[:, -2:] = 1

        flags = np.zeros_like(im2, dtype='u1')
        flags[5, 5] = 5
        exp_flags = np.zeros_like(im2, dtype='u1')
        exp_flags[3, 6] = 5
        exp_flags[0, :] = (PixelMaskFlags.REMOVED |
                           PixelMaskFlags.OUT_OF_BOUNDS).value
        exp_flags[:, -2:] = (PixelMaskFlags.REMOVED |
                             PixelMaskFlags.OUT_OF_BOUNDS).value

        expect_unct = np.ones_like(im2, dtype='f8')
        expect_unct[0, :] = np.nan
        expect_unct[:, -2:] = np.nan

        frame1 = FrameData(im1, dtype='f8', flags=flags)
        frame1.meta['moving'] = False
        frame1.uncertainty = np.ones_like(im1)
        frame2 = FrameData(im2, dtype='f8', flags=flags)
        frame2.meta['moving'] = True
        frame2.uncertainty = np.ones_like(im2)

        ar = CrossCorrelationRegister()
        frame_reg = ar.register_framedata(frame1, frame2,
                                          cval=cval, inplace=inplace)

        assert_equal(frame_reg.data, expect)
        assert_equal(frame_reg.mask, mask)
        assert_equal(frame_reg.uncertainty, expect_unct)
        assert_equal(frame_reg.meta['astropop registration'],
                     'cross-correlation')
        assert_equal(frame_reg.meta['astropop registration_shift_x'], 2)
        assert_equal(frame_reg.meta['astropop registration_shift_y'], -1)
        assert_equal(frame_reg.meta['astropop registration_rot'], 0)
        assert_equal(frame_reg.meta['moving'], True)
        if inplace:
            assert_is(frame_reg, frame2)
        else:
            assert_is_not(frame_reg, frame2)

    def test_register_image_equal(self):
        im = gen_image((50, 50), [25], [25], [10000], 10, 0, sigma=3)
        ar = CrossCorrelationRegister()
        im_reg, mask_reg, tform = ar.register_image(im, im)
        assert_is(im_reg, im)
        assert_equal(im_reg, im)
        assert_equal(mask_reg, np.zeros_like(im))
        assert_equal(tform.translation, [0, 0])

    @pytest.mark.parametrize('inplace', [True, False])
    def test_register_frame_equal(self, inplace):
        im = gen_image((50, 50), [25], [25], [10000], 10, 0, sigma=3)
        im = FrameData(im)
        flags = np.zeros((50, 50), dtype=np.uint8)
        flags[25, 25] = 5
        im.flags = flags
        ar = CrossCorrelationRegister()
        im_reg = ar.register_framedata(im, im, inplace=inplace)
        if inplace:
            assert_is(im_reg, im)
        else:
            assert_is_not(im_reg, im)
        assert_equal(im_reg.data, im.data)
        assert_equal(im_reg.mask, np.zeros_like(im))
        assert_equal(im_reg.flags, flags)
        assert_equal(im_reg.meta['astropop registration_shift_x'], 0)
        assert_equal(im_reg.meta['astropop registration_shift_y'], 0)


class Test_Register_FrameData_List:
    _shifts = [(0, 0), (-1, 22.4), (15.5, 3.2), (2.2, -1.75), (-5.4, 0.5)]

    def gen_frame_list(self, size):
        sky = 800
        rdnoise = 10
        n = 100
        x, y, f = gen_position_flux(np.array(size)+80, n, 1e4, 4e6)
        x -= 40
        y -= 40

        frame_list = []
        for shift in self._shifts:
            x1, y1, flux1 = gen_positions_transformed(x, y, f, *shift, size)
            im1 = gen_image(size, x1, y1, flux1,
                            sky, rdnoise, sigma=2)
            frame = FrameData(im1, meta={'test expect_shift_x': shift[0],
                                         'test expect_shift_y': shift[1]})
            frame_list.append(frame)

        return frame_list

    def test_error_unkown_algorithm(self):
        with pytest.raises(ValueError, match='Algorithm noexisting unknown.'):
            register_framedata_list([FrameData([[1]]) for i in range(10)],
                                    algorithm='noexisting')
        with pytest.raises(ValueError, match='Algorithm noexisting unknown.'):
            compute_shift_list([FrameData([[1]]) for i in range(10)],
                               algorithm='noexisting')

    def test_error_non_framedata(self):
        with pytest.raises(TypeError, match='Only a list of FrameData'):
            register_framedata_list([np.zeros((10, 10)) for i in range(10)])
        with pytest.raises(TypeError, match='Only a list of FrameData'):
            compute_shift_list([np.zeros((10, 10)) for i in range(10)])

    def test_error_non_iterable_list(self):
        with pytest.raises(TypeError):
            register_framedata_list(10)
        with pytest.raises(TypeError):
            compute_shift_list(10)

    def test_error_incompatible_shapes(self):
        frame_list = [FrameData(np.zeros((i+1, i+1))) for i in range(10)]
        with pytest.raises(ValueError, match='incompatible shapes'):
            register_framedata_list(frame_list)
        with pytest.raises(ValueError, match='incompatible shapes'):
            compute_shift_list(frame_list)

    @pytest.mark.parametrize('inplace', [True, False])
    def test_register_framedata_crosscorr(self, inplace):
        frame_list = self.gen_frame_list((1024, 1024))
        reg_list = register_framedata_list(frame_list,
                                           algorithm='cross-correlation',
                                           inplace=inplace,
                                           upsample_factor=10, space='real')
        assert_equal(len(frame_list), len(reg_list))
        for org, reg in zip(frame_list, reg_list):
            if inplace:
                assert_is(org, reg)
            else:
                assert_is_not(org, reg)
            for i in ['x', 'y']:
                ap_reg_shift = reg.meta[f'astropop registration_shift_{i}']
                ex_reg_shift = org.meta[f'test expect_shift_{i}']
                assert_almost_equal(ap_reg_shift, ex_reg_shift, decimal=0)

        if not inplace:
            shift_list = compute_shift_list(frame_list,
                                            algorithm='cross-correlation',
                                            upsample_factor=10, space='real')
            assert_equal(len(frame_list), len(shift_list))
            assert_almost_equal(shift_list, self._shifts, decimal=0)

    @pytest.mark.parametrize('inplace', [True, False])
    def test_register_framedata_asterism(self, inplace):
        frame_list = self.gen_frame_list((1024, 1024))
        reg_list = register_framedata_list(frame_list,
                                           algorithm='asterism-matching',
                                           inplace=inplace,
                                           max_control_points=30,
                                           detection_threshold=5)
        assert_equal(len(frame_list), len(reg_list))
        for org, reg in zip(frame_list, reg_list):
            if inplace:
                assert_is(org, reg)
            else:
                assert_is_not(org, reg)
            for i in ['x', 'y']:
                ap_reg_shift = reg.meta[f'astropop registration_shift_{i}']
                ex_reg_shift = org.meta[f'test expect_shift_{i}']
                assert_almost_equal(ap_reg_shift, ex_reg_shift, decimal=0)

        if not inplace:
            shift_list = compute_shift_list(frame_list,
                                            algorithm='asterism-matching',
                                            max_control_points=30,
                                            detection_threshold=5)
            assert_equal(len(frame_list), len(shift_list))
            assert_almost_equal(shift_list, self._shifts, decimal=0)

    def test_register_framedata_list_ref_image(self):
        frame_list = self.gen_frame_list((1024, 1024))
        reg_list = register_framedata_list(frame_list,
                                           algorithm='asterism-matching',
                                           ref_image=4,
                                           max_control_points=30,
                                           detection_threshold=5)
        assert_equal(len(frame_list), len(reg_list))
        ref_shift = np.array(self._shifts[4])

        for org, reg in zip(frame_list, reg_list):
            for i, ref in zip(['x', 'y'], ref_shift):
                ap_reg_shift = reg.meta[f'astropop registration_shift_{i}']
                ex_reg_shift = org.meta[f'test expect_shift_{i}'] - ref
                assert_almost_equal(ap_reg_shift, ex_reg_shift, decimal=0)

        shift_list = compute_shift_list(frame_list,
                                        ref_image=4,
                                        algorithm='asterism-matching',
                                        max_control_points=30,
                                        detection_threshold=5)
        assert_equal(len(frame_list), len(shift_list))
        assert_almost_equal(shift_list, self._shifts - ref_shift, decimal=0)

    def test_register_framedata_list_clip(self):
        frame_list = self.gen_frame_list((512, 1024))
        reg_list = register_framedata_list(frame_list, clip_output=True,
                                           inplace=True,
                                           algorithm='asterism-matching',
                                           max_control_points=30,
                                           detection_threshold=5)

        assert_equal(len(frame_list), len(reg_list))
        for org, reg in zip(frame_list, reg_list):
            assert_is(org, reg)
            for i in ['x', 'y']:
                ap_reg_shift = reg.meta[f'astropop registration_shift_{i}']
                ex_reg_shift = org.meta[f'test expect_shift_{i}']
                assert_almost_equal(ap_reg_shift, ex_reg_shift, decimal=0)
            assert_equal(reg.meta['astropop trimmed_section'], '6:-16,2:-23')
            # x: 6:-16, y: 2:-23
            assert_equal(reg.shape, (1024-23-2, 512-6-16))
            # no masked pixel should remain
            assert_false(np.any(reg.mask))

    def test_register_framedata_list_skip_failure_default(self):
        # defult behavior is raise error
        frame_list = self.gen_frame_list((512, 1024))
        frame_list[2].data = np.ones((1024, 512))

        with pytest.raises(ValueError):
            register_framedata_list(frame_list, algorithm='asterism-matching')

        with pytest.raises(ValueError):
            compute_shift_list(frame_list, algorithm='asterism-matching')

    def test_register_framedata_list_skip_failure_false(self):
        frame_list = self.gen_frame_list((512, 1024))
        frame_list[2].data = np.ones((1024, 512))

        with pytest.raises(ValueError):
            register_framedata_list(frame_list, algorithm='asterism-matching',
                                    skip_failure=False)

        with pytest.raises(ValueError):
            compute_shift_list(frame_list, algorithm='asterism-matching',
                               skip_failure=False)

    @pytest.mark.parametrize('cval,expct_cval', [(np.nan, np.nan),
                                                 ('median', 1),
                                                 ('mean', 1),
                                                 (0, 0)])
    def test_register_framedata_list_skip_failure_true(self, cval, expct_cval):
        frame_list = self.gen_frame_list((512, 1024))
        frame_list[2].data = np.ones((1024, 512))

        reg_list = register_framedata_list(frame_list, clip_output=True,
                                           inplace=False,
                                           algorithm='asterism-matching',
                                           max_control_points=30,
                                           detection_threshold=5,
                                           cval=cval,
                                           skip_failure=True)

        assert_equal(len(frame_list), len(reg_list))
        assert_is_none(reg_list[2].meta['astropop registration_shift_x'])
        assert_is_none(reg_list[2].meta['astropop registration_shift_y'])
        assert_is_none(reg_list[2].meta['astropop registration_rot'])
        assert_equal(reg_list[2].meta['astropop registration'], 'failed')
        assert_equal(reg_list[2].data, np.full(reg_list[2].shape, expct_cval))
        assert_true(np.all(reg_list[2].mask))

        for org, reg in zip(frame_list, reg_list):
            assert_equal(reg.meta['astropop trimmed_section'], '6:-3,2:-23')
            # x: 6:-3, y: 2:-23, since frame[2] is not available
            assert_equal(reg.shape, (1024-23-2, 512-6-3))

        shift_list = compute_shift_list(frame_list,
                                        algorithm='asterism-matching',
                                        max_control_points=30,
                                        detection_threshold=5,
                                        skip_failure=True)
        shift_list_expt = np.array(self._shifts)
        shift_list_expt[2][:] = np.nan
        assert_almost_equal(shift_list, shift_list_expt, decimal=1)

    def test_register_framedata_erases_wcs_and_warns(self, caplog):
        from astropy.wcs import WCS

        wcs = WCS(naxis=2)
        f1 = FrameData(np.zeros((16, 16)))
        f2 = FrameData(np.ones((16, 16)), wcs=wcs)
        reg = CrossCorrelationRegister()
        with caplog.at_level('WARNING', logger='astropop'):
            out = reg.register_framedata(f1, f2, cval=0)
        assert_is_none(out.wcs)
        assert_in('will be erased', caplog.text)

    def test_cross_correlation_legacy_skimage_return_error(self, monkeypatch):
        import skimage

        monkeypatch.setattr(skimage, '__version__', '0.20.0')
        reg = CrossCorrelationRegister()
        assert_equal(reg._pcc.keywords.get('return_error'), 'always')

    def test_clip_output_nonsquare_nonpositive_shifts(self):
        rng = np.random.default_rng(7)
        y, x = np.indices((40, 80))
        base = rng.normal(0, 0.01, (40, 80))
        for cx, cy in ((20, 15), (50, 22), (35, 30), (62, 12)):
            base += 50 * np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / 4.0)
        # Moving frame rolled by (-3, -5) gives shifts (-5, -3), leaving xmax=ymax=0.
        moving = np.roll(base, (-3, -5), axis=(0, 1))
        reg_list = register_framedata_list(
            [FrameData(base), FrameData(moving)],
            clip_output=True,
            cval=0,
        )
        assert_equal(reg_list[0].shape, (37, 75))
        assert_equal(reg_list[1].shape, (37, 75))
        assert_equal(reg_list[0].meta['astropop trimmed_section'], '5:80,3:40')

    @pytest.mark.parametrize('ref_image', [0, 2, -1])
    def test_compute_shift_list_progressive_asterism(self, ref_image):
        frame_list = self.gen_frame_list((1024, 1024))
        with warnings.catch_warnings():
            warnings.simplefilter('error', UserWarning)
            shift_list = compute_shift_list(
                frame_list,
                algorithm='asterism-matching',
                ref_image=ref_image,
                progressive=True,
                max_control_points=30,
                detection_threshold=5,
            )
        ref_idx = ref_image if ref_image >= 0 else len(frame_list) + ref_image
        ref_shift = np.array(self._shifts[ref_idx])
        assert_equal(len(shift_list), len(frame_list))
        assert_equal(shift_list[ref_idx], [0, 0])
        assert_almost_equal(shift_list, self._shifts - ref_shift, decimal=0)

    @pytest.mark.parametrize('ref_image', [0, 2])
    def test_compute_shift_list_progressive_crosscorr_warns(self, ref_image):
        frame_list = self.gen_frame_list((512, 512))
        with pytest.warns(UserWarning, match='propagated errors'):
            shift_list = compute_shift_list(
                frame_list,
                algorithm='cross-correlation',
                ref_image=ref_image,
                progressive=True,
                upsample_factor=10,
                space='real',
            )
        ref_shift = np.array(self._shifts[ref_image])
        assert_equal(len(shift_list), len(frame_list))
        assert_equal(shift_list[ref_image], [0, 0])
        assert_almost_equal(shift_list, self._shifts - ref_shift, decimal=0)

    def test_compute_shift_list_progressive_large_drift(self):
        # Total drift exceeds the image width so frame 0 and the last frame
        # have zero overlap, while consecutive frames overlap substantially.
        size = (256, 256)
        sky = 800
        rdnoise = 5
        expected_shifts = [(i * 60.0, i * 25.0) for i in range(6)]
        # Generate stars over a wide canvas covering the entire drifted path.
        x, y, f = gen_position_flux(np.array([900, 600]), 250, 1e4, 4e6)
        x -= 400
        y -= 200

        frames = []
        for sx, sy in expected_shifts:
            x1, y1, flux1 = gen_positions_transformed(x, y, f, sx, sy, size)
            im = gen_image(size, x1, y1, flux1, sky, rdnoise, sigma=2)
            frames.append(FrameData(im))

        # Direct registration fails because later frames do not overlap ref_image=0.
        direct = compute_shift_list(
            frames,
            algorithm='asterism-matching',
            skip_failure=True,
            max_control_points=40,
            detection_threshold=5,
        )
        assert_true(np.isnan(direct[-1]).all())

        # Progressive registration recovers the full cumulative shift.
        progressive = compute_shift_list(
            frames,
            algorithm='asterism-matching',
            progressive=True,
            max_control_points=40,
            detection_threshold=5,
        )
        assert_equal(progressive[0], [0, 0])
        assert_almost_equal(progressive, expected_shifts, decimal=0)

    @pytest.mark.parametrize('ref_image', [0, 4])
    def test_compute_shift_list_progressive_skip_failure(self, ref_image):
        frame_list = self.gen_frame_list((512, 1024))
        frame_list[2].data = np.ones((1024, 512))

        with pytest.raises(ValueError):
            compute_shift_list(
                frame_list,
                algorithm='asterism-matching',
                ref_image=ref_image,
                progressive=True,
                skip_failure=False,
            )

        shift_list = compute_shift_list(
            frame_list,
            algorithm='asterism-matching',
            ref_image=ref_image,
            progressive=True,
            skip_failure=True,
            max_control_points=30,
            detection_threshold=5,
        )
        ref_shift = np.array(self._shifts[ref_image])
        expected = np.array(self._shifts) - ref_shift
        expected[2][:] = np.nan
        assert_almost_equal(shift_list, expected, decimal=0)

    def test_compute_shift_list_progressive_window(self):
        rng = np.random.default_rng(123)
        base = np.zeros((100, 120))
        base[35:55, 45:65] = rng.uniform(1, 10, (20, 20))
        im1 = np.roll(base, (3, -4), axis=(0, 1))
        im2 = np.roll(base, (6, -8), axis=(0, 1))
        decoy = rng.uniform(100, 1000, (20, 20))
        for im in (base, im1, im2):
            im[:20, :20] = decoy
        frames = [FrameData(base), FrameData(im1), FrameData(im2)]
        window = (slice(25, 75), slice(30, 90))

        with pytest.warns(UserWarning, match='propagated errors'):
            shifts = compute_shift_list(
                frames,
                algorithm='cross-correlation',
                window=window,
                progressive=True,
            )
        assert_almost_equal(shifts, [[0, 0], [-4, 3], [-8, 6]], decimal=5)

    def test_compute_shift_list_empty_single_and_invalid_ref(self):
        assert_equal(compute_shift_list([]), [])
        assert_equal(compute_shift_list([], progressive=True), [])

        frame = FrameData(np.zeros((16, 16)))
        with pytest.warns(UserWarning, match='propagated errors'):
            assert_equal(compute_shift_list([frame], progressive=True), [[0, 0]])

        with pytest.raises(IndexError, match='ref_image'):
            compute_shift_list([frame], ref_image=2)
        with pytest.raises(IndexError, match='ref_image'):
            compute_shift_list([frame], ref_image=-2, progressive=True)


class TestStellarGeometry:
    """Verify registration against known sky motion and detector coordinates."""

    center = np.array([95.5, 79.5])
    stars = np.random.default_rng(15).uniform([20, 20], [160, 140], (40, 2))
    offsets = np.array([[0, 0], [8, -6], [-7, 6], [6, 8], [-5, -7]])
    window = (slice(7, 155), slice(8, 180))

    @staticmethod
    def _detector(fields, origin=(0, 0)):
        # Separate geometric accuracy from noisy centroid measurement.
        def detect(image, *args):
            xy = fields[int(image[0, 0])] - origin
            return dict(x=xy[:, 0], y=xy[:, 1], flux=np.arange(len(xy)))
        return detect

    @staticmethod
    def _frames(count):
        return [FrameData(np.full((160, 192), float(i)), uncertainty=2) for i in range(count)]

    @classmethod
    def _raw(cls, ideal):
        # Analytic inverse of a separable quadratic SIP, with no AP/BP.
        a = np.array([0.00045, -0.00035])
        return cls.center + (np.sqrt(1 + 4 * a * (ideal - cls.center)) - 1) / (2 * a)

    @classmethod
    def _wcs(cls):
        from astropy.wcs import Sip, WCS

        a, b = np.zeros((3, 3)), np.zeros((3, 3))
        a[2, 0], b[0, 2] = 0.00045, -0.00035
        wcs = WCS(naxis=2)
        wcs.sip = Sip(a, b, None, None, cls.center + 1)
        return wcs

    @pytest.mark.parametrize('algorithm', ['source-matching', 'delaunay', 'asterism-matching'])
    @pytest.mark.parametrize('order', [2, 3, 4])
    def test_polynomial(self, algorithm, order):
        def warp(xy):
            u, v = ((xy - self.center) / 80).T
            return xy + np.column_stack((0.6 * u**order - v * u, -0.75 * v**order)) + [2, -3]

        src = self.stars
        dst = warp(src)[::-1]
        frames = self._frames(2)
        options = dict(detection_function=self._detector([src, dst], [8, 7]), window=self.window,
                       transform='polynomial', order=order)
        cls = {'delaunay': DelaunayRegister, 'source-matching': SourceMatchingRegister,
               'asterism-matching': AsterismRegister}[algorithm]
        model = cls(**options).compute_transform(frames[0].data, frames[1].data)
        # Check stars withheld from both matching and fitting.
        probe = np.array([[16., 25.], [82., 93.], [142., 110.]])
        np.testing.assert_allclose(model(probe), warp(probe), atol=1e-7)
        np.testing.assert_allclose(model.inverse(warp(probe)), probe, atol=2e-6)
        np.testing.assert_allclose(compute_shift_list(frames, algorithm, **options)[1], [2, -3], atol=1e-7)

    def test_delaunay_rotated_images(self):
        rng = np.random.default_rng(13)
        stars = rng.uniform(40, 216, (40, 2))
        from skimage.transform import SimilarityTransform

        expected = SimilarityTransform(rotation=0.23, scale=0.92, translation=[30., -18.])
        frames = []
        for xy in (stars[:-4], expected(stars[4:])[::-1]):
            flux = np.linspace(1e4, 5e4, len(xy))
            image = gen_image((256, 256), *xy.T, flux, sky=100, rdnoise=1, sigma=1.3, skip_poisson=True)
            frames.append(FrameData(image))
        shifts = compute_shift_list(frames, 'delaunay')
        np.testing.assert_allclose(shifts[1], expected.translation, atol=0.15)
        aligned = register_framedata_list(frames, 'delaunay')
        assert aligned[1].meta['astropop registration_rot'] == pytest.approx(np.rad2deg(0.23), abs=0.05)
        assert aligned[1].meta['astropop registration'] == 'delaunay'

    @pytest.mark.parametrize('bad', ['line', 'random', 'few'])
    def test_delaunay_no_consensus(self, bad):
        xy = self.stars
        if bad == 'line':
            xy = np.column_stack((xy[:, 0], xy[:, 0]))
        elif bad == 'random':
            xy = np.random.default_rng(25).uniform(10, 150, xy.shape)
        else:
            xy = xy[:2]
        with pytest.raises((ValueError, RuntimeError)):
            compute_shift_list(self._frames(2), 'delaunay', detection_function=self._detector([self.stars, xy]))

    @pytest.mark.parametrize('bundle', [False, True])
    @pytest.mark.parametrize('family', ['similarity', 'affine', 'polynomial'])
    def test_progressive_rotation(self, family, bundle):
        from skimage.transform import SimilarityTransform

        frames = self._frames(5)
        poses = [SimilarityTransform(rotation=i * 0.04, scale=1.01**i, translation=[4*i, -2*i])
                 for i in range(-2, 3)]
        fields = [pose(self.stars) for pose in poses]
        opts = dict(ref_image=-3, progressive=True, bundle_adjustment=bundle, transform=family,
                    detection_function=self._detector(fields))
        shifts = compute_shift_list(frames, 'delaunay', **opts)
        point = self.center if family == 'polynomial' else np.zeros(2)
        expected = [pose(point)[0] - point for pose in poses]
        np.testing.assert_allclose(shifts, expected, atol=1e-5)
        aligned = register_framedata_list(frames, 'delaunay', **opts)
        for result, pose in zip(aligned, poses):
            assert result.meta['astropop registration_rot'] == pytest.approx(np.rad2deg(pose.rotation), abs=1e-5)

    @pytest.mark.parametrize('mode', ['sip', 'wcs', 'shared'])
    def test_distortion(self, mode):
        fields = [self._raw(self.stars + delta) for delta in self.offsets]
        frames = self._frames(len(fields))
        opts = dict(window=self.window, detection_function=self._detector(fields, [8, 7]), progressive=True)
        if mode == 'shared':
            opts.update(bundle_adjustment='shared')
        else:
            wcs = self._wcs()
            opts.update(distortion=wcs.sip if mode == 'sip' else wcs, bundle_adjustment=mode == 'wcs')
        shifts = compute_shift_list(frames, 'source-matching', **opts)
        expected = self._raw(self.center + self.offsets) - self.center
        np.testing.assert_allclose(shifts, expected, atol=0.004 if mode == 'shared' else 2e-6)

        # A linear intensity ramp measures the actual sampling position at
        # a held-out detector pixel, independent of the metadata.
        frames[-1].data[20:140, 20:170] = np.arange(20., 170.)
        aligned = register_framedata_list(frames, 'source-matching', **opts)
        star = np.array([56., 67.])
        ideal = star + (star - self.center)**2 * [0.00045, -0.00035]
        sample = self._raw(ideal + self.offsets[-1])
        assert aligned[-1].data[67, 56] == pytest.approx(sample[0], abs=0.01)
        assert aligned[-1].mask[:, 0].all()
        assert np.isnan(aligned[-1].uncertainty[0, 0])
        assert aligned[-1].uncertainty[67, 56] == pytest.approx(2)
        assert frames[-1].data[67, 56] == 56

    def test_euclidean(self):
        from skimage.transform import SimilarityTransform

        rigid = SimilarityTransform(rotation=0.1, translation=[2, 4])
        fields = [self.stars, rigid(self.stars)]
        detector = self._detector(fields)
        reg = DelaunayRegister(transform='euclidean', detection_function=detector)
        model = reg.compute_transform(*(f.data for f in self._frames(2)))
        np.testing.assert_allclose(model(self.stars), fields[1], atol=1e-8)

    @pytest.mark.parametrize('options', [dict(transform='unknown'), dict(transform='polynomial', order=5),
                                         dict(distortion='bad'), dict(bundle_adjustment='unknown'),
                                         dict(bundle_adjustment='shared', transform='affine'),
                                         dict(bundle_adjustment=True, transform='euclidean')])
    def test_invalid_configuration(self, options):
        with pytest.raises(ValueError):
            compute_shift_list(self._frames(2), 'source-matching', skip_failure=True, **options)

    def test_degenerate_shared_solution(self):
        frames = self._frames(3)
        fields = [self.stars + [5*i, 0] for i in range(3)]
        opts = dict(bundle_adjustment='shared', detection_function=self._detector(fields))
        with pytest.raises(ValueError, match='rank deficient'):
            compute_shift_list(frames, 'source-matching', **opts)
        shifts = compute_shift_list(frames, 'source-matching', skip_failure=True, **opts)
        np.testing.assert_allclose(shifts, [[0, 0], [5, 0], [10, 0]], atol=1e-8)

    def test_progressive_skips_broken_link(self):
        # No direct overlap between the first and last catalogs.
        stars = np.random.default_rng(39).uniform([0, 15], [450, 135], (180, 2))
        fields = []
        for dx in (0, -65, -130, -130, -195, -260):
            xy = stars + [dx, 0]
            fields.append(xy[(xy[:, 0] > 0) & (xy[:, 0] < 192)])
        fields[2] = fields[2][:1]
        frames = self._frames(len(fields))
        opts = dict(detection_function=self._detector(fields), skip_failure=True, max_control_points=100,
                    progressive=True, bundle_adjustment=True)
        shifts = compute_shift_list(frames, 'source-matching', **opts)
        np.testing.assert_allclose(shifts[-1], [-260, 0], atol=1e-6)
        assert np.isnan(shifts[2]).all()
        result = register_framedata_list(frames, 'source-matching', inplace=True, **opts)
        assert all(a is b for a, b in zip(result, frames))
        assert result[2].meta['astropop registration'] == 'failed'
        assert result[2].mask.all()
        assert result[-1].meta['astropop registration_shift_x'] == pytest.approx(-260)
        assert result[-1].mask.all()

    def test_unknown_detector_is_not_an_unknown_algorithm(self):
        with pytest.raises(KeyError, match='missing-detector'):
            compute_shift_list(self._frames(2), 'source-matching', detection_function='missing-detector')

    def test_windowed_sip_pair(self):
        fields = [self._raw(self.stars + delta) for delta in self.offsets[:2]]
        reg = SourceMatchingRegister(window=self.window, distortion=self._wcs(),
                                     detection_function=self._detector(fields, [8, 7]))
        model = reg.compute_transform(*(frame.data for frame in self._frames(2)))
        # Test both directions outside the detection window as well as inside.
        probe = np.array([[3., 5.], [50., 75.], [179., 152.]])
        expected = self._raw(probe + self.offsets[1])
        np.testing.assert_allclose(model(self._raw(probe)), expected, atol=2e-6)
        np.testing.assert_allclose(model.inverse(expected), self._raw(probe), atol=2e-6)

    def test_polynomial_insufficient_stars(self):
        fields = [self.stars[:6] + delta for delta in self.offsets[:2]]
        with pytest.raises(RuntimeError, match='at least 7'):
            compute_shift_list(self._frames(2), 'source-matching', transform='polynomial',
                               detection_function=self._detector(fields))

    def test_progressive_correlation_with_identical_neighbor(self):
        image = np.zeros((64, 64))
        image[20:25, 25:33] = 1
        frames = [FrameData(np.roll(image, dx, axis=1)) for dx in [0, 3, 3, 6]]
        with pytest.warns(UserWarning, match='cross-correlation'):
            aligned = register_framedata_list(frames, progressive=True, cval=0)
        for frame in aligned:
            np.testing.assert_allclose(frame.data, image, atol=1e-8)

    def test_small_offset_partial_overlap_and_flux_limit(self):
        # Four common bright stars and two unmatched detections in each list.
        # The more numerous faint stars follow a different translation.
        ref = self.stars[:18]
        mov = ref.copy()
        mov[:12] += [4, 0]
        mov[12:14] = [[1, 1], [180, 150]]
        mov[14:] += [2.75, -1.25]
        mov[14:] = mov[14:][::-1]
        opts = dict(detection_function=self._detector([ref, mov], [8, 7]), window=self.window, match_radius=0.5)
        frames = self._frames(2)
        shifts = compute_shift_list(frames, 'small-offset', max_control_points=6, **opts)
        np.testing.assert_allclose(shifts[1], [2.75, -1.25])
        shifts = compute_shift_list(frames, 'small-offset', **opts)
        np.testing.assert_allclose(shifts[1], [4, 0], atol=1e-10)

    def test_small_offset_one_to_one(self):
        # Both left stars prefer the same target. The second choice is
        # required to beat a competing, perfectly aligned three-star group.
        ref = np.array([[10., 10], [10.7, 10], [30, 30], [50, 50], [80, 80], [100, 100], [120, 120]])
        mov = ref + [3., 0]
        mov[0, 0], mov[1, 0] = 13.45, 14.25
        mov[4:] -= [6, 0]
        reg = SmallOffsetRegister(detection_function=self._detector([ref, mov]), match_radius=0.6)
        model = reg.compute_transform(*(f.data for f in self._frames(2)))
        np.testing.assert_allclose(model.translation, [3.25, 0])

    def test_small_offset_equal_counts_prefer_tighter_fit(self):
        ref = self.stars[:8]
        mov = ref + [-3., 1]
        mov[:4] += np.column_stack(([5.7, 6.1, 5.8, 6.4], np.zeros(4)))
        reg = SmallOffsetRegister(detection_function=self._detector([ref, mov]))
        model = reg.compute_transform(*(f.data for f in self._frames(2)))
        np.testing.assert_allclose(model.translation, [-3, 1])

    def test_small_offset_intersection(self):
        # No single measured offset can match all three stars. The best
        # bounded correction lies inside the overlap of their disks.
        ref = self.stars[:3]
        angles = np.arange(3) * 2*np.pi/3
        mov = ref + [2., -3.] + 0.9*np.column_stack((np.cos(angles), np.sin(angles)))
        shifts = compute_shift_list(self._frames(2), 'small-offset', detection_function=self._detector([ref, mov]))
        np.testing.assert_allclose(shifts[1], [2, -3])

    def test_small_offset_no_double_counting(self):
        ref = np.array([[30., 40], [30.2, 40], [30.4, 40]])
        mov = np.array([[31., 40], [90., 40], [60., 70]])
        with pytest.raises(RuntimeError, match='distinct pairs'):
            compute_shift_list(self._frames(2), 'small-offset', detection_function=self._detector([ref, mov]))

    def test_small_offset_dual_beam(self):
        # The wrong beam has more matches, but lies outside the prior.
        ordinary = self.stars[:9]
        extra = ordinary + [10, 42]
        ref = np.vstack((ordinary, extra[:3]))
        shift = np.array([15., -9.])
        mov = np.vstack((ordinary[:3], extra)) + shift
        opts = dict(detection_function=self._detector([ref, mov]), search_radius=3)
        frames = self._frames(2)
        with pytest.raises(RuntimeError, match='candidate pairs'):
            compute_shift_list(frames, 'small-offset', **opts)
        shifts = compute_shift_list(frames, 'small-offset', initial_offset=(14., -8.), **opts)
        np.testing.assert_allclose(shifts[1], shift)
        opts['search_radius'] = 55
        shifts = compute_shift_list(frames, 'small-offset', **opts)
        np.testing.assert_allclose(shifts[1], shift + [10, 42])

    def test_small_offset_progressive(self):
        frames = self._frames(4)
        opts = dict(detection_function=self._detector([self.stars + [4*i, -i] for i in range(4)]),
                    search_radius=5, skip_failure=True)
        direct = compute_shift_list(frames, 'small-offset', **opts)
        assert np.isnan(direct[-1]).all()
        aligned = register_framedata_list(frames, 'small-offset', progressive=True, **opts)
        assert aligned[-1].meta['astropop registration'] == 'small-offset'
        assert aligned[-1].meta['astropop registration_shift_x'] == pytest.approx(12)
        assert aligned[-1].meta['astropop registration_shift_y'] == pytest.approx(-3)

    @pytest.mark.parametrize('options', [dict(initial_offset=(np.nan, 0)), dict(initial_offset=(1,)),
                                         dict(search_radius=-1), dict(match_radius=0), dict(transform='affine')])
    def test_small_offset_invalid_options(self, options):
        with pytest.raises(ValueError):
            SmallOffsetRegister(**options)

    @pytest.mark.parametrize('offsets,expected', [([1, 1, 1, -0.8], 0.2), ([1.3, 1.3, 1.3], 1.0)])
    def test_small_offset_constrained_mean(self, offsets, expected):
        # A free mean would drop a star or leave the allowed search disk.
        ref = self.stars[:len(offsets)]
        mov = ref + np.column_stack((offsets, np.zeros(len(offsets))))
        shifts = compute_shift_list(self._frames(2), 'small-offset', search_radius=1,
                                    detection_function=self._detector([ref, mov]))
        np.testing.assert_allclose(shifts[1], [expected, 0], atol=1e-10)

    def test_small_offset_two_active_constraints(self):
        # The two bottom pairs limit y to sqrt(1 - 0.8**2) = 0.6 at x=0.
        # The unconstrained mean at y=0.775 would lose both of them.
        ref = self.stars[:4]
        mov = ref + [[-0.8, 0], [0.8, 0], [0, 1.55], [0, 1.55]]
        shifts = compute_shift_list(self._frames(2), 'small-offset', match_radius=1,
                                    detection_function=self._detector([ref, mov]))
        np.testing.assert_allclose(shifts[1], [0, 0.6], atol=1e-10)
