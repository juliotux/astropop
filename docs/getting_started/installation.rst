.. include:: ../references.txt

Installation
============

Requirements
------------

The main dependencies of |astropop| are:

- Python 3.11 or newer
- NumPy 2.0 or newer
- Astropy 7.0 or newer
- SciPy 1.13 or newer
- Photutils 3.0 or newer

The complete runtime dependency list and optional extras are declared in
``pyproject.toml``; pip installs the required Python packages automatically.
Released versions can have different requirements, so consult the metadata of
the version installed.

Binary wheels include the native astrometry kernels. Building from a source
archive requires a C++17 compiler. The build installs NumPy headers in its
isolated environment and retries without OpenMP if necessary. For a Python
build without the extension, set ``ASTROPOP_BUILD_ASTROMETRY=0`` before
installing the source archive. The :doc:`astrometry guide <../modules/astrometry/index>`
describes the in-process solvers. Only :doc:`the command wrapper
<../modules/astrometry/astrometry_net>` needs the external program.

Create an environment and install a release
-------------------------------------------

Choose a virtual environment or a conda environment. With Python's built-in
virtual environments:

.. code-block:: console

    $ python -m venv .venv

Activate it with ``source .venv/bin/activate`` on Linux/macOS, or
``.venv\Scripts\Activate.ps1`` in Windows PowerShell. Alternatively, create and
activate a conda environment:

.. code-block:: console

    $ conda create -n astropop -c conda-forge python=3.14 pip

    $ conda activate astropop

Install Astropop using that environment's interpreter:

.. code-block:: console

    $ python -m pip install astropop

To include optional plotting support:

.. code-block:: console

    $ python -m pip install 'astropop[all]'

For an editable checkout, install from the repository root:

.. code-block:: console

    $ git clone https://github.com/sparc4-dev/astropop.git

    $ cd astropop

    $ python -m pip install -e '.[all,test,docs]'

The ``test`` extra installs test helpers; ``docs`` installs documentation
packages. Building this development documentation requires Python 3.12 or
newer for automatic annotation rendering; the maintained documentation builds
use Python 3.14. Runtime use of Astropop still supports Python 3.11.
Some scientific dependencies contain compiled extensions. Prefer
available binary wheels or install the corresponding packages in your conda
environment; building those dependencies from source may require compilers.

.. _install-conda:

Install with conda, conda-forge or mamba
----------------------------------------

Conda and mamba can install binary builds of the scientific dependencies and
the optional Astrometry.net solver in one environment. The command below uses
only ``conda-forge``: ``--override-channels`` excludes channels configured in
your ``.condarc``. See conda's `channel management guide
<https://docs.conda.io/projects/conda/en/stable/user-guide/tasks/manage-channels.html>`_.
``mamba`` accepts the same environment-creation command.

Create the environment with the scientific dependencies and, optionally, the
``astrometry`` package, which provides the ``solve-field`` program:

.. code-block:: console

    $ conda create -n astropop -c conda-forge --override-channels \
        python=3.14 pip numpy scipy astropy photutils scikit-image \
        scikit-learn astroquery astroscrappy matplotlib astrometry

    $ conda activate astropop

Omit ``astrometry`` if you will not use the Astrometry.net solver; it can also
be added later with ``conda install -c conda-forge --override-channels astrometry``.
Then install Astropop with pip inside the activated environment. pip installs
missing requirements and may replace packages whose versions do not satisfy
Astropop's package metadata:

.. code-block:: console

    $ python -m pip install astropop

Check that the solver is visible to Astropop (it must be on the ``PATH`` of the
activated environment):

.. code-block:: console

    $ solve-field --help

Conda installs the solver program but not the astrometric index files, which are
large (up to many gigabytes for fine scales). Download the index series that
match your field of view from the `Astrometry.net data page
<https://data.astrometry.net/>`_ and list their directory in the
``astrometry.cfg`` file used by ``solve-field``. See
:doc:`../modules/astrometry/index` for how Astropop passes these settings.

Use the environment in Jupyter
------------------------------

Install Jupyter and register a kernel from the activated environment:

.. code-block:: console

    $ python -m pip install jupyterlab ipykernel

    $ python -m ipykernel install --user --name astropop --display-name "Python (astropop)"

    $ jupyter lab

Select **Python (astropop)** in the notebook's kernel menu. After changing the
installation, restart the kernel and rerun the notebook from the start. Check
its interpreter and imported package path (the paths depend on your machine)::

    >>> import sys
    >>> import astropop

    >>> print('Interpreter:', sys.executable)  # doctest: +ELLIPSIS
    Interpreter: ...
    >>> print('Imported package:', astropop.__file__)  # doctest: +ELLIPSIS
    Imported package: ...

The ``latest`` documentation describes the development branch. An installed
release may have older signatures; use documentation for that release or an
editable development checkout when following examples for unreleased features.

Astrometry.net is optional external software
--------------------------------------------

The Astrometry.net solver wrappers additionally need the ``solve-field``
executable and appropriate local index files. pip installation of Astropop does
not install that executable or the index data; the simplest way to get the
executable is the ``astrometry`` conda-forge package (see :ref:`install-conda`). Other modules, including manual
WCS construction, do not require Astrometry.net. See :doc:`../modules/astrometry/index`
for solver configuration. Online catalog queries additionally require access
to their external services; ordinary image reductions do not.

First calculation
-----------------

Continue with :doc:`first_steps` to construct an image and inspect arithmetic.

Running checks and building the documentation
---------------------------------------------

From an editable checkout with the corresponding extras installed:

.. code-block:: console

    $ python -m pytest tests docs --remote-data=none

    $ python -m sphinx -b html docs docs/_build/html

The documentation build generates notebook downloads from the tutorial pages;
it does not execute remote-query recipes. The ordinary test command
uses recorded catalog responses; live catalog conformance is a separate,
explicit check described in :doc:`../development/testing`.

.. currentmodule:: None

.. py:data:: astropop.__version__

    Installed Astropop version string. For an editable checkout the version is
    derived from Git metadata by setuptools-scm. Print this value and
    ``astropop.__file__`` when diagnosing an unexpected notebook installation.
