Internal extension interfaces
=============================

The bases below explain the implementation hierarchy referenced by the public
API. They are internal extension points, not additional user-facing reduction
functions. Applications should normally use the concrete registration, online
catalog, and polarimetry classes documented in the module chapters.

Registration
------------

.. autoclass:: astropop.image.register._BaseRegister
    :members: compute_transform, register_image, register_framedata, _compute_transform

.. autoclass:: astropop.image.register._SourceRegister
    :show-inheritance:
    :members: _centroids, _pairs, _match

.. autoclass:: astropop.image.register.sources._Fit

.. autoclass:: astropop.image.register.transforms.PixelMap
    :members: inverse

Online catalogs
---------------

.. autoclass:: astropop.catalogs._sources_catalog._OnlineSourcesCatalog
    :members: available_filters, center, radius, filters, _setup_catalog, _do_query

Dual-beam polarimetry
---------------------

.. autoclass:: astropop.polarimetry._DualBeamPolarimetry
    :members: compute, _half_fit, _quarter_fit
