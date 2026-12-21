Benchmarking the astrometric solvers
====================================

How accurately can a plate solution place a star in the corner of a crowded
image? Here we know the sky coordinates of **every pixel**, so we can measure
the error even where there are no catalog matches. We solve one noisy image
of the field around Barnard's star with all four single-frame solvers.
To see how to use QuadHash on observed images, follow the reductions of
:doc:`HD 5980 <../../tutorials/real_data/real_data_hd5980>` and
:doc:`Hilt 781 <../../tutorials/real_data/real_data_sparc4>`.

For image-to-image alignment, see the :ref:`registration benchmark <registration-benchmark>`.

Results for one exposure
------------------------

Each row uses the same 252 measured centroids. **ms** is the median wall time
per solve after one warm-up. **Median** and **P95** give the median and 95th
percentile angular error in **arcseconds** on a uniform 33 × 33 grid spanning
the detector. **Corner** is the largest error at the four corner pixel
centers. The grid compares the returned WCS with the input sky projection
independently of which stars a solver accepts. The plate column reports
the returned model. SIP2 is quadratic, SIP3 and TPV here are cubic.

.. csv-table:: Measured time and sky error for five runs per configuration
    :file: algorithms_benchmark.csv
    :header-rows: 1
    :widths: 32 12 14 14 14 14

.. plot::
    :include-source: false
    :alt: Time and sky error for quadratic and cubic SIP fits with each solver.
    :caption: Each line connects two fits to the same image. Lower is more accurate and farther left is faster. Both axes are logarithmic.

    import csv
    import matplotlib.pyplot as plt

    with open('algorithms_benchmark.csv') as stream:
        rows = list(csv.DictReader(stream))

    fig, ax = plt.subplots(figsize=(7.4, 4.2), layout='constrained')
    for name in ['QuadHash 2024 native', 'Template native', 'LogPolar auto', 'Astrometry.net']:
        pair = [r for r in rows if r['Solver'] == name and r['Plate'] in ('SIP2', 'SIP3')]
        times = [float(r['ms']) for r in pair]
        errors = [float(r['P95']) for r in pair]
        line, = ax.loglog(times, errors, lw=1.5, label=name.split()[0])
        for row, t, e in zip(pair, times, errors):
            ax.scatter(t, e, marker='o' if row['Plate'] == 'SIP2' else '^',
                       s=60, color=line.get_color())

    ax.set(xlabel='Solve time (ms)', ylabel='95th percentile error (arcsec)',
           title='Quadratic (circles) and cubic (triangles) SIP fits')
    ax.grid(alpha=.2)
    ax.legend(loc='center left', bbox_to_anchor=(1, .5))

Three choices explain much of the variation.

* **Distortion order.** For native QuadHash, raising the order from two to
  three reduced the worst corner error from 3.64 to 0.065 arcsec for about
  4 ms more per solve. A quadratic cannot represent the injected cubic term.
  A higher order needs well-spread reference stars. Check independent stars
  before using it on sparse fields.
* **Catalog epoch.** Keeping the cubic fit but building the index at J2016.0
  raised the median error from 0.0064 to 0.0495 arcsec. This changes the
  positions of *all* references. A successful match can hide an epoch error.
* **Search strategy.** Native and Python QuadHash gave the same grid errors
  to the precision shown. The native cubic solve took about half the time.
  The template was already close enough for guided LogPolar to succeed.
  A dense rotation and scale search added time without improving this fit.

Making the exposure
-------------------

The script follows :doc:`../../tutorials/astrometry_catalogs/catalog_playground`.
It queries Gaia DR3 [1]_ within 0.09 degrees of ICRS (269.45°, +4.72°),
keeping sources with proper motions and G brighter than 20. It moves the
1,227 positions from J2016.0 to J2024.0 along their measured directions of
motion. Gaia's right ascension component already includes the cosine of
declination. This constant angular motion model omits parallax and perspective
acceleration. `Barnard's star
<https://simbad.harvard.edu/simbad/sim-id?Ident=Gaia+DR3+4472832130942575872>`_
(Gaia DR3 4472832130942575872) moves 83.15 arcsec, about 245 pixels
at the central scale, and lands near pixel (546, 959).

The 1024 × 1024 detector uses the `SPARC4 channel 1 scale
<https://coast.lna.br/home/sparc4/information-for-users>`_ of 0.339 arcsec/pixel.
Schlindwein et al. [2]_ report distortion reaching about 5 arcsec near the
edges of SPARC4. We model this with a radial cubic. For detector coordinates
:math:`(u,v)` relative to the center, the forward SIP correction in pixels is

.. math::

    (\Delta u, \Delta v) = \frac{5}{s R^3}(u^2+v^2)(u,v),

where :math:`s` is the scale in arcsec/pixel and :math:`R` is the distance
to a corner pixel center. The displacement grows from zero to 14.75 pixels.
This is a synthetic stress test. The coefficients do not calibrate an
individual SPARC4 camera.

The inverse WCS places 463 stars on the detector. Each contributes a Moffat
profile with FWHM 4 pixels, power 2.5 and integrated signal
:math:`10^{0.4(27-G)}` electrons before stamp truncation. We add a sky of
100 electrons/pixel, Poisson noise and 4 electrons RMS read noise, with
random seed 52. The simulated detector remains linear even for Barnard's
star. Only the centroids measured by ``daofind`` at five times the background
noise enter the solves.

What the solvers receive
------------------------

* :doc:`QuadHash <quadhash>` searches a local index of the 180 brightest
  catalog rows using 1–4 arcmin quads and a 0.31–0.37 arcsec/pixel scale
  interval. The 2016 rows deliberately use the original reference positions.
  The detector image is always at J2024.0.
* :ref:`Template <astrometry-template>` and :doc:`LogPolar <logpolar>`
  receive the full propagated catalog and a north-up linear WCS centered at
  (269.451°, +4.719°) with 0.34 arcsec/pixel. Guided mode skips coarse
  matching. Auto can accept the initial plate or try a translation before
  searching rotation and scale. Dense mode requests the full search.
  Photometric fitting is disabled.
* :doc:`Astrometry.net <astrometry_net>` uses a local preset-0 index built
  from the propagated catalog and the same scale bounds as QuadHash. Only
  this wrapper takes one-based pixel positions. Each call includes writing
  the source list, starting the external command, reading the index and
  loading the solution. Use an installation without additional matching
  indexes to reproduce the comparison.

The Python and native labels refer to the solver's ``use_c`` option.
Image creation, detection, building indexes, solver construction and grid
scoring are outside the timer. Building a QuadHash index took about 3 ms
and building the external index took 280 ms in this run. These are single
setup measurements. The solvers have different prior information and setup
costs, so the table describes these workflows on one field.

Reproducing the measurements
----------------------------

Download :download:`benchmark_astrometry.py <../../../benchmark/benchmark_astrometry.py>`
and run it in an environment with Astropop installed. The first run downloads
the Gaia rows. Subsequent runs reuse the CSV. Build the native extension to
include both backends and install ``solve-field`` and ``build-astrometry-index``
to include the external comparison.

.. code-block:: console

    $ export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
    $ python benchmark_astrometry.py --catalog barnard.csv --repeats 5 --output results.csv

The :download:`published table <algorithms_benchmark.csv>` contains the
median of each metric over five timed runs on Linux with an Intel Core
i7-9750H, Python 3.14, NumPy 2.5.4, Astropy 8.0.2, Photutils 3.1.1 and
Astrometry.net 0.97. Building the documentation reads the saved table
offline.

References
----------

.. [1] Gaia Collaboration (2023), Gaia Data Release 3. Summary of the content
       and survey properties, :doi:`10.1051/0004-6361/202243940`.
.. [2] Schlindwein et al. (2024), `Photometric characterization of SPARC4
       <https://sab-astro.org.br/wp-content/uploads/2024/05/WagnerSchlindwein2.pdf>`_,
       section 3.1 and figure 1.
