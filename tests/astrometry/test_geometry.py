"""Unit tests for astropop.astrometry.core.geometry."""

from __future__ import annotations

import numpy as np
import pytest
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.time import Time

from astropop.astrometry.core.geometry import (Transform2D, fit_affine, fit_similarity, gnomonic_deproject,
                                               gnomonic_project, project_radec, propagate_proper_motion, radec_to_xyz,
                                               tangent_basis, xyz_to_radec)


def test_radec_xyz_roundtrip_and_poles():
    ra = np.array([0.0, 90.0, 180.0, 275.3, 12.5, 45.0])
    dec = np.array([0.0, 45.0, -30.0, -72.1647, 90.0, -90.0])
    xyz = radec_to_xyz(ra, dec)
    assert xyz.shape == (6, 3)
    np.testing.assert_allclose(np.linalg.norm(xyz, axis=1), 1.0, atol=1e-14)

    ra_out, dec_out = xyz_to_radec(xyz)
    np.testing.assert_allclose(dec_out, dec, atol=1e-12)
    # Away from poles, RA must roundtrip modulo 360
    np.testing.assert_allclose(ra_out[:4] % 360.0, ra[:4] % 360.0, atol=1e-12)


@pytest.mark.parametrize('ra0,dec0', [(0.0, 0.0), (14.98, -72.16), (0.0, 90.0), (123.4, -90.0)])
def test_tangent_basis_orthonormal_and_gnomonic_roundtrip(ra0, dec0):
    center = radec_to_xyz(ra0, dec0)
    c, e_w, e_n = tangent_basis(center)
    np.testing.assert_allclose(np.linalg.norm(c), 1.0, atol=1e-14)
    np.testing.assert_allclose(np.linalg.norm(e_w), 1.0, atol=1e-14)
    np.testing.assert_allclose(np.linalg.norm(e_n), 1.0, atol=1e-14)
    assert abs(np.dot(c, e_w)) < 1e-14
    assert abs(np.dot(c, e_n)) < 1e-14
    assert abs(np.dot(e_w, e_n)) < 1e-14

    rng = np.random.default_rng(7)
    offsets_rad = rng.uniform(-0.02, 0.02, size=(10, 2))
    sky_xyz = gnomonic_deproject(offsets_rad, c)
    reproj = gnomonic_project(sky_xyz, c)
    np.testing.assert_allclose(reproj, offsets_rad, atol=1e-13)


def test_gnomonic_project_behind_horizon_returns_nan():
    c = radec_to_xyz(0.0, 0.0)
    anti = radec_to_xyz(180.0, 0.0)
    proj = gnomonic_project(anti, c)
    assert np.all(np.isnan(proj))


def test_project_radec_conformal_at_hd5980():
    # HD 5980 near Dec = -72.16 deg: equal angular offsets RA/cos(Dec) vs Dec
    ra0, dec0 = 14.9833, -72.1647
    delta_arcsec = 300.0
    delta_deg = delta_arcsec / 3600.0
    ra = np.array([ra0, ra0 + delta_deg / np.cos(np.radians(dec0)), ra0])
    dec = np.array([dec0, dec0, dec0 + delta_deg])
    xy = project_radec(ra, dec, ra0, dec0, unit='arcsec')
    d_east = np.linalg.norm(xy[1] - xy[0])
    d_north = np.linalg.norm(xy[2] - xy[0])
    np.testing.assert_allclose(d_east, delta_arcsec, rtol=1e-3)
    np.testing.assert_allclose(d_north, delta_arcsec, rtol=1e-3)


def test_propagate_proper_motion():
    c = SkyCoord(ra=[10.0, 20.0] * u.deg, dec=[-30.0, 40.0] * u.deg, pm_ra_cosdec=[100.0, -50.0] * u.mas / u.yr,
                 pm_dec=[0.0, 80.0] * u.mas / u.yr, obstime=Time('J2016.0'))
    c2 = propagate_proper_motion(c, Time('J2026.0'))
    sep = c.separation(c2).to(u.arcsec).value
    # 10 yr * 100 mas/yr = 1.0 arcsec
    np.testing.assert_allclose(sep[0], 1.0, atol=1e-2)
    # Orthogonal PM at 20 deg: sqrt(50^2 + 80^2)*10 mas = 0.9434 arcsec
    np.testing.assert_allclose(sep[1], 0.9434, atol=1e-2)


def test_propagate_proper_motion_mixed_nan():
    c = SkyCoord(ra=[10.0, 20.0] * u.deg, dec=[-30.0, 40.0] * u.deg, pm_ra_cosdec=[150.0, np.nan] * u.mas / u.yr,
                 pm_dec=[0.0, np.nan] * u.mas / u.yr, obstime=Time('J2016.0'))
    c2 = propagate_proper_motion(c, Time('J2026.0'))
    assert np.all(np.isfinite(c2.ra.deg))
    assert np.all(np.isfinite(c2.dec.deg))
    sep = c.separation(c2).to(u.arcsec).value
    # First star moves 1.5 arcsec; second lacks PM so keeps catalog coordinates
    np.testing.assert_allclose(sep[0], 1.5, atol=1e-2)
    np.testing.assert_allclose(sep[1], 0.0, atol=1e-6)


@pytest.mark.parametrize('reflect', [False, True])
def test_fit_similarity_and_inverse(reflect):
    rng = np.random.default_rng(123)
    src = rng.uniform(0, 500, size=(30, 2))
    theta = np.radians(37.0)
    scale = 1.25
    rot = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    if reflect:
        rot = rot @ np.diag([1.0, -1.0])
    shift = np.array([120.0, -45.0])
    dst = (scale * (src @ rot.T)) + shift

    tf = fit_similarity(src, dst, allow_reflection=reflect)
    assert isinstance(tf, Transform2D)
    np.testing.assert_allclose(tf.apply(src), dst, atol=1e-10)
    np.testing.assert_allclose(tf.scale, scale, atol=1e-10)
    np.testing.assert_allclose(tf.translation, shift, atol=1e-10)
    assert tf.parity == (-1 if reflect else 1)

    inv = tf.inverse()
    np.testing.assert_allclose(inv.apply(dst), src, atol=1e-10)


def test_fit_affine():
    rng = np.random.default_rng(99)
    src = rng.uniform(-100, 100, size=(25, 2))
    a_true = np.array([[1.04, 0.18], [-0.21, 0.96]])
    t_true = np.array([33.0, -19.0])
    dst = src @ a_true.T + t_true
    tf = fit_affine(src, dst)
    np.testing.assert_allclose(tf.apply(src), dst, atol=1e-10)
    np.testing.assert_allclose(tf.inverse().apply(dst), src, atol=1e-10)


def test_mixed_pm_preserves_distance_radial_velocity_and_frame():
    """A missing neighbor must not alter a valid star's space motion (review 11)."""
    c = SkyCoord(ra=[120, 121] * u.deg, dec=[-30, -31] * u.deg, distance=[1, 2] * u.pc,
                 radial_velocity=[200, 100] * u.km / u.s, pm_ra_cosdec=[1000, np.nan] * u.mas / u.yr,
                 pm_dec=[500, 20] * u.mas / u.yr, obstime=Time('J2000'))
    expected = c[:1].apply_space_motion(new_obstime=Time('J2030'))
    actual = propagate_proper_motion(c, 'J2030')
    assert actual[:1].separation(expected).arcsec[0] < 1e-8
    np.testing.assert_allclose(actual[:1].distance, expected.distance)
    np.testing.assert_allclose(actual[:1].radial_velocity, expected.radial_velocity)
    assert actual.obstime == Time('J2030')
    assert np.isfinite(actual[1].ra.deg)
    # The finite declination component of the second star is retained.
    assert abs(actual[1].dec.deg - c[1].dec.deg) > 1e-5


def test_pm_missing_epoch_is_reported():
    c = SkyCoord(ra=[10] * u.deg, dec=[20] * u.deg, pm_ra_cosdec=[100] * u.mas / u.yr, pm_dec=[0] * u.mas / u.yr)
    with pytest.raises(ValueError, match='obstime'):
        propagate_proper_motion(c, 'J2026')
