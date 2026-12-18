# Licensed under a 3-clause BSD style license - see LICENSE.rst

import numpy as np
import pytest
from scipy.integrate import dblquad, quad

from astropop.math.models import (
    GaussianEquations,
    MoffatEquations,
    PSFGaussian1D,
    PSFGaussian2D,
    PSFGaussianRadial,
    PSFMoffat1D,
    PSFMoffat2D,
    PSFMoffatRadial,
)
from astropop.testing import assert_almost_equal, assert_equal


class TestMoffatEquations:

    def test_moffat_2d_normalization(self):
        assert_almost_equal(MoffatEquations.normalize(2, 1.5), 0.5 / (4 * np.pi))

    def test_moffat_fwhm(self):
        assert_almost_equal(MoffatEquations.fwhm(2, 1.5), 2 * 2 * np.sqrt(2**(1 / 1.5) - 1))

    def test_moffat_radial_integral(self):
        v = quad(MoffatEquations.model_radial, a=0, b=np.inf, args=(2, 1.5, 1, 0))[0]
        assert_almost_equal(v, 0.5)

    def test_moffat_1D_integral(self):
        v = quad(MoffatEquations.model_1d, a=-np.inf, b=np.inf, args=(0, 2, 1.5, 1, 0))[0]
        assert_almost_equal(v, 1)

    def test_moffat_2D_integral(self):
        v = dblquad(MoffatEquations.model_2d, -np.inf, np.inf, lambda x: -np.inf, lambda x: np.inf,
                    args=(0, 0, 2, 1.5, 1, 0))[0]
        assert_almost_equal(v, 1)


class TestGaussianEquations:

    def test_gaussian_2d_normalization(self):
        assert_almost_equal(GaussianEquations.normalize_2d(2, 2), 1 / (2 * np.pi * 2 * 2))

    def test_gaussian_1d_normalization(self):
        assert_almost_equal(GaussianEquations.normalize_1d(2), 1 / (np.sqrt(2 * np.pi) * 2))

    def test_gaussian_fwhm(self):
        assert_almost_equal(GaussianEquations.fwhm(2), 2 * 2 * np.sqrt(2 * np.log(2)))

    def test_gaussian_radial_integral(self):
        v = quad(
            GaussianEquations.model_radial,
            a=0,
            b=np.inf,
            # f, sx, sky
            args=(1, 2, 0))[0]
        assert_almost_equal(v, 0.5)

    def test_gaussian_1D_integral(self):
        v = quad(
            GaussianEquations.model_1d,
            a=-np.inf,
            b=np.inf,
            # x0, f, sx, sky
            args=(0, 1, 2, 0))[0]
        assert_almost_equal(v, 1)

    def test_gaussian_2D_integral(self):
        v = dblquad(
            GaussianEquations.model_2d,
            -np.inf,
            np.inf,
            lambda x: -np.inf,
            lambda x: np.inf,
            # x0, y0, f, sx, sy, theta, sky
            args=(0, 0, 1, 2, 2, 0, 0))[0]
        assert_almost_equal(v, 1)


class TestMoffatModels:

    def test_model_radial_normalized(self):
        # moffat model need to be normalized to 1
        m = PSFMoffatRadial(flux=1, width=2, power=1.5, sky=0)
        i = quad(m, a=0, b=np.inf)[0]
        assert_almost_equal(i, 0.5)

    def test_model_1d_normalized(self):
        # moffat model need to be normalized to 1
        m = PSFMoffat1D(x_0=0, flux=1, width=2, power=1.5, sky=0)
        i = quad(m, a=-np.inf, b=np.inf)[0]
        assert_almost_equal(i, 1)

    def test_model_2d_normalized(self):
        # moffat model need to be normalized to 1
        m = PSFMoffat2D(x_0=0, y_0=0, flux=1, width=2, power=1.5, sky=0)
        i = dblquad(m, -np.inf, np.inf, lambda x: -np.inf, lambda x: np.inf)[0]
        assert_almost_equal(i, 1)

    def test_model_radial_pnames(self):
        m = PSFMoffatRadial(flux=1, width=2, power=1.5, sky=0)
        # ensure names order
        assert_equal(m.param_names, ['flux', 'width', 'power', 'sky'])

    def test_model_1d_pnames(self):
        m = PSFMoffat1D(x_0=0, flux=1, width=2, power=1.5, sky=0)
        # ensure names order
        assert_equal(m.param_names, ['x_0', 'flux', 'width', 'power', 'sky'])

    def test_model_2d_pnames(self):
        m = PSFMoffat2D(x_0=0, y_0=0, flux=1, width=2, power=1.5, sky=0)
        # ensure names order
        assert_equal(m.param_names, ['x_0', 'y_0', 'flux', 'width', 'power', 'sky'])

    def test_model_radial_fwhm(self):
        m = PSFMoffatRadial(flux=1, width=2, power=1.5, sky=0)
        assert_almost_equal(m.fwhm, 2 * 2 * np.sqrt(2**(1 / 1.5) - 1))

    def test_model_1d_fwhm(self):
        m = PSFMoffat1D(x_0=0, flux=1, width=2, power=1.5, sky=0)
        assert_almost_equal(m.fwhm, 2 * 2 * np.sqrt(2**(1 / 1.5) - 1))

    def test_model_2d_fwhm(self):
        m = PSFMoffat2D(x_0=0, y_0=0, flux=1, width=2, power=1.5, sky=0)
        assert_almost_equal(m.fwhm, 2 * 2 * np.sqrt(2**(1 / 1.5) - 1))


class TestGaussianModels:

    def test_model_radial_normalized(self):
        # gaussian model need to be normalized to 1
        m = PSFGaussianRadial(flux=1, sigma=2, sky=0)
        i = quad(m, a=0, b=np.inf)[0]
        assert_almost_equal(i, 0.5)

    def test_model_1d_normalized(self):
        # gaussian model need to be normalized to 1
        m = PSFGaussian1D(x_0=0, flux=1, sigma=2, sky=0)
        i = quad(m, a=-np.inf, b=np.inf)[0]
        assert_almost_equal(i, 1)

    def test_model_2d_normalized(self):
        # gaussian model need to be normalized to 1
        m = PSFGaussian2D(x_0=0, y_0=0, flux=1, sigma_x=2, sigma_y=2, sky=0)
        i = dblquad(m, -np.inf, np.inf, lambda x: -np.inf, lambda x: np.inf)[0]
        assert_almost_equal(i, 1)

    def test_model_radial_pnames(self):
        m = PSFGaussianRadial(flux=1, sigma=2, sky=0)
        # ensure names order
        assert_equal(m.param_names, ['flux', 'sigma', 'sky'])

    def test_model_1d_pnames(self):
        m = PSFGaussian1D(x_0=0, flux=1, sigma=2, sky=0)
        # ensure names order
        assert_equal(m.param_names, ['x_0', 'flux', 'sigma', 'sky'])

    def test_model_2d_pnames(self):
        m = PSFGaussian2D(x_0=0, y_0=0, flux=1, sigma_x=2, sigma_y=2, sky=0)
        # ensure names order
        assert_equal(m.param_names, ['x_0', 'y_0', 'flux', 'sigma_x', 'sigma_y', 'theta', 'sky'])

    def test_model_radial_fwhm(self):
        m = PSFGaussianRadial(flux=1, sigma=2, sky=0)
        assert_almost_equal(m.fwhm, 2 * (2 * np.sqrt(2 * np.log(2))))

    def test_model_1d_fwhm(self):
        m = PSFGaussian1D(x_0=0, flux=1, sigma=2, sky=0)
        assert_almost_equal(m.fwhm, 2 * (2 * np.sqrt(2 * np.log(2))))

    def test_model_2d_fwhm(self):
        m = PSFGaussian2D(x_0=0, y_0=0, flux=1, sigma_x=2, sigma_y=2, sky=0)
        assert_almost_equal(m.fwhm, 2 * (2 * np.sqrt(2 * np.log(2))))
        m = PSFGaussian2D(x_0=0, y_0=0, flux=1, sigma_x=2, sigma_y=1, sky=0)
        assert_almost_equal(m.fwhm, 1.5 * (2 * np.sqrt(2 * np.log(2))))


class TestModelRegressions:

    def test_model_set_fwhm_keeps_each_model(self):
        model = PSFGaussian2D(x_0=[0, 0], y_0=[0, 0], flux=[1, 1], sigma_x=[1, 2], sigma_y=[3, 6], theta=[0, 0],
                              sky=[0, 0], n_models=2)
        assert_almost_equal(model.fwhm, GaussianEquations.fwhm(np.array([2, 4])))

    def test_gaussian_1d_flux_is_line_integral(self):
        model = PSFGaussian1D(flux=17, sigma=2, sky=0)
        integral, _ = quad(model, -np.inf, np.inf)
        assert_almost_equal(integral, 17)

    def test_model_fit_bounds_exclude_singular_normalizations(self):
        for cls in (PSFMoffat1D, PSFMoffat2D, PSFMoffatRadial, PSFGaussian1D, PSFGaussian2D, PSFGaussianRadial):
            model = cls()
            for name in ('width', 'sigma', 'sigma_x', 'sigma_y'):
                if name in model.param_names:
                    assert getattr(model, name).bounds[0] > 0
            if 'power' in model.param_names:
                assert model.power.bounds[0] > 1
        assert_equal(PSFGaussian2D().theta.bounds, (None, None))

    def test_analytical_fit_derivatives_match_centered_differences(self):
        x = np.array([-1.7, -0.2, 0.8, 2.3])
        y = np.array([0.5, -1.2, 1.7, 0.3])
        for cls in (PSFMoffat1D, PSFMoffat2D, PSFMoffatRadial, PSFGaussian1D, PSFGaussian2D, PSFGaussianRadial):
            for flux in (0., 17.):
                model = cls(flux=flux, sky=2)
                if 'theta' in model.param_names:
                    model.theta = 37
                    model.sigma_x, model.sigma_y = 1.3, 2.1
                coordinates = (x, y) if model.n_inputs == 2 else (x, )
                parameters = model.parameters.copy()
                derivatives = model.fit_deriv(*coordinates, *parameters)
                assert_equal(len(derivatives), len(parameters))
                for i, derivative in enumerate(derivatives):
                    plus, minus = parameters.copy(), parameters.copy()
                    step = 1e-5 * max(1., abs(parameters[i]))
                    plus[i] += step
                    minus[i] -= step
                    expected = (model.evaluate(*coordinates, *plus) - model.evaluate(*coordinates, *minus)) / (2 * step)
                    np.testing.assert_allclose(derivative, expected, rtol=2e-6, atol=2e-8)

    @pytest.mark.parametrize(
        'model_class', [PSFMoffat1D, PSFMoffat2D, PSFMoffatRadial, PSFGaussian1D, PSFGaussian2D, PSFGaussianRadial])
    def test_analytical_derivatives_integrate_with_astropy_fitting(self, model_class):
        from astropy.modeling.fitting import TRFLSQFitter

        truth = model_class(flux=20, sky=2)
        if 'theta' in truth.param_names:
            truth.theta, truth.sigma_x, truth.sigma_y = 25, 1.3, 2.1
        if truth.n_inputs == 2:
            y, x = np.mgrid[-4:5:0.5, -4:5:0.5]
            coordinates = (x, y)
        else:
            coordinates = (np.linspace(-4, 4, 40), )
        expected = truth(*coordinates)
        initial = truth.copy()
        initial.flux = 18
        initial.sky = 2.1
        fitted = TRFLSQFitter()(initial, *coordinates, expected)
        np.testing.assert_allclose(fitted(*coordinates), expected, rtol=1e-6, atol=1e-7)

    def test_equation_helpers_retain_extended_precision_coordinates(self):
        coordinates = np.array([-1., 0., 1.], dtype=np.longdouble)
        gaussian = GaussianEquations.model_1d(coordinates, 0, 10, 1.2, 2)
        moffat = MoffatEquations.model_1d(coordinates, 0, 1.2, 2.5, 10, 2)
        assert_equal(gaussian.dtype, np.dtype(np.longdouble))
        assert_equal(moffat.dtype, np.dtype(np.longdouble))
