Welcome to Astropop
===================

Astropop is a Python toolkit for reducing and measuring astronomical CCD
images. It covers the steps between raw FITS files and scientific products:
calibration and combination of images, registration, aperture photometry,
astrometric calibration and catalog matching, and polarimetry. Image values,
units, uncertainties and pixel quality flags travel together through the whole
reduction, so you can see how an error estimate or a rejected pixel affects a
final result.

New to Astropop? Follow the path below. You do not need Astrometry.net, a
network connection, or your own data to start: the tutorials use a small
offline data set.

.. py:module:: astropop

Where to start
--------------

1. **Install Astropop** (about five minutes). :doc:`getting_started/installation`
   shows how to create a clean Python environment and install the package with
   ``pip``. It also explains the two optional pieces: plotting support
   (``astropop[all]``) and the external Astrometry.net ``solve-field`` program,
   which is only needed for its solver wrappers.
2. **Run a first calculation.** :doc:`getting_started/first_steps` builds a
   small image container with units and uncertainties and does arithmetic with
   it, which confirms that the installation works.
3. **Download the example data.** :doc:`getting_started/examples` provides the
   data archive and notebook setup used by every tutorial.
4. **Learn the conventions.** :doc:`getting_started/conventions` explains pixel
   origins (zero-based NumPy against one-based FITS), which is the most common
   source of off-by-one errors when mixing tools.
5. **Pick a workflow.** Follow a complete, runnable tutorial for your goal (see
   the table below).

If something fails, :doc:`getting_started/troubleshooting` lists common
symptoms with a minimal check and a recovery for each.

How the documentation is organized
----------------------------------

.. list-table::
    :header-rows: 1
    :widths: 22 78

    * - Section
      - What you will find
    * - :doc:`Getting started <getting_started/index>`
      - Installation, a first calculation, the example data, coordinate
        conventions and troubleshooting. Read this first.
    * - :doc:`Tutorials <tutorials/index>`
      - Complete workflows, each with inputs, processing order and saved
        products: :doc:`CCD reduction <tutorials/ccd_reduction/index>`,
        :doc:`photometry <tutorials/photometry/index>`,
        :doc:`astrometry and catalogs <tutorials/astrometry_catalogs/index>`,
        :doc:`polarimetry <tutorials/polarimetry/index>` and
        :doc:`diagnostics <tutorials/diagnostics/index>`. Use these to learn
        how the pieces fit together.
    * - :doc:`Modules and reference <modules/index>`
      - One chapter per component (``FrameData``, quantities with uncertainties,
        image processing, photometry, polarimetry, astrometry, catalogs, file
        collections and utilities). Each explains the underlying method, gives
        short examples and ends with the API reference. Use these when you know
        what you want to do and need the details.
    * - :doc:`Development <development/index>`
      - How to run the tests, build this documentation and contribute.
    * - :doc:`Project <project/index>`
      - Version changes, how to cite Astropop, and credits.

.. toctree::
    :maxdepth: 1
    :hidden:

    getting_started/index
    tutorials/index
    modules/index
    development/index
    project/index
