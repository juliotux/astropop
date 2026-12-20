Matching by position and magnitude
==================================

In a crowded field the nearest catalog entry can be a much fainter
neighbor. ``match_catalog_position_magnitude`` compares candidates inside
an angular gate using positions in degrees and magnitudes in compatible
bands. A magnitude residual adds information about identity [1]_.

For separation :math:`r` in arcseconds, position scale :math:`\sigma_p`,
instrumental magnitude :math:`m`, reference magnitude :math:`M` and
zero point :math:`Z`, the implemented cost is

.. math::

    c=\frac{r^2}{\sigma_p^2}
       +\frac{(m+Z-M)^2}
       {\sigma_m^2+\sigma_M^2+\sigma_{\rm floor}^2}.

``mag_sigma`` supplies the floor. ``max_mag_diff`` removes pairs with
larger absolute magnitude residuals. A missing magnitude adds
``missing_mag_penalty`` when photometry is in use. Supply ``zp_offset``
if known. Otherwise the routine can estimate it from positional neighbors
with outlier rejection. Inspect ``zp_scatter`` before relying on that fit.

.. code-block:: pycon

    >>> from astropop.astrometry import match_catalog_position_magnitude

    >>> # The closer neighbor is six magnitudes too faint.
    >>> ra = [10. + .1/3600, 10. + .4/3600]
    >>> match = match_catalog_position_magnitude(
    ...     [10.], [0.], ra, [0., 0.], obs_mag=[-12.],
    ...     ref_mag=[18., 12.], zp_offset=24., limit_angle_arcsec=1.)
    >>> print(match.ref_indices.tolist(), match.sep_arcsec.round(2).tolist())
    [1] [0.4]

``one_to_one=True`` solves a minimum-cost assignment on each connected
group of candidates. ``False`` allows different observations to reuse a
reference. Mask rows with ``matched_mask`` before indexing. An unmatched
row has index ``-1``, which NumPy would interpret as the last catalog row.

``match_sources_catalog`` accepts a ``SourcesCatalog``, propagates proper
motion for ``obstime`` and selects the requested ``band``. A numeric
``limit_angle`` is in arcseconds. With ``return_details=True`` it returns
a catalog in observation order and the numerical ``CatalogMatchResult``.
The cost ranks possible matches. Use :doc:`identification` when a plausible
position alone should be insufficient to accept a counterpart.

.. plot::
    :include-source: false
    :alt: Two candidate stars at different angular separations and magnitude differences against contours of match cost.
    :caption: A slightly more distant star with compatible brightness can have a much smaller joint cost.

    import matplotlib.pyplot as plt
    import numpy as np

    r, dm = np.meshgrid(np.linspace(0, 1), np.linspace(-1.3, 1.3, 100))
    fig, ax = plt.subplots(figsize=(6, 3.6), layout='constrained')
    cs = ax.contour(r, dm, (r/.3)**2 + (dm/.3)**2, levels=[1, 3, 6, 10, 16], colors='0.6')
    ax.clabel(cs)
    for x, y, label in [(.1, 1., 'Nearest'), (.4, .05, 'Lowest cost')]:
        ax.scatter(x, y, s=60)
        ax.annotate(label, (x, y), xytext=(8, 0), textcoords='offset points')
    ax.set(xlabel='Separation (arcsec)', ylabel='Magnitude residual (mag)')

.. [1] Wilson & Naylor (2018), `Improving catalogue matching with photometry <https://arxiv.org/abs/1710.04896>`_.
