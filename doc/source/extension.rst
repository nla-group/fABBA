Variants and extension points
=============================

``fABBA`` uses sorted greedy aggregation and a radius ``alpha``. ``ABBA`` uses
k-means with a requested cluster count ``k``. ``ABBAbase`` accepts a clustering
object exposing ``fit_predict``. A cluster count must be feasible for the
available compressed pieces. These classes share the univariate representation
of length/increment centers and a symbol alphabet.

.. doctest::

   >>> import numpy as np
   >>> from fABBA import ABBA
   >>> x = np.array([0., 1., 0., 1., 0.])
   >>> model = ABBA(tol=0.001, k=2, max_len=1, verbose=0)
   >>> symbols = model.fit_transform(x)
   >>> np.allclose(model.inverse_transform(symbols, start=x[0]), x)
   True

Use :doc:`JABBA <multivariate>` to share a codebook across series. QABBA and
XABBA also expose ``bits_for_len`` and ``bits_for_inc`` to control the
precision of segment durations and increments. Widths of 8, 16, 32 and 64 bits
map directly to NumPy integer types. Other widths use 64-bit integers for
simulation.

Image helpers
-------------

``image_compress(model, image, adjust=True)`` flattens an array into a signal and
records image shape and optional normalization on the estimator.
``image_decompress(model, symbols)`` reconstructs, rounds and casts to uint8.
This conversion is intended for 8-bit image workflows, not arbitrary floating
point arrays. It does not provide a general-purpose lossless image codec.
For a floating point array, reshape explicitly and use the numerical APIs.
