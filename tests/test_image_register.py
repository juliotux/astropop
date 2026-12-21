# Licensed under a 3-clause BSD style license - see LICENSE.rst
# flake8: noqa: F403, F405

import warnings

import pytest
import numpy as np
from astropop.image.register import AsterismRegister, \
                                    SourceMatchingRegister, \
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

    def test_fractional_drift(self):
        # The brightest star leaves the field. A different star is close
        # enough to pass the coarse search but has an inconsistent offset.
        reference = self._image(extra=[60, 91])
        moving = self._image(2.35, -1.75, seed=1, extra=[66, 89])
        reg = SourceMatchingRegister()
        aligned, mask, transform = reg.register_image(reference, moving)
        np.testing.assert_allclose(transform.translation, [2.35, -1.75], atol=0.03)
        np.testing.assert_array_equal(transform.params[:2, :2], np.eye(2))
        assert mask[:, -1].all() and mask[0].all()
        # Independently check the resampled peak of the brightest common star.
        peak = np.unravel_index(aligned[69:80, 118:129].argmax(), (11, 11))
        assert peak == (5, 5)

    @pytest.mark.parametrize('cls', [AsterismRegister, SourceMatchingRegister])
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
