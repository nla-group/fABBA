Inspect compression and digitization
====================================

.. meta::
   :description: Compare the polygonal and symbolic reconstructions of one time series with compress, digitize, inverse_digitize, quantize and inverse_compress.

When a reconstruction misses a peak, first check the polygonal approximation. If the peak is already missing, reduce ``tol`` or limit segment length. If the peak disappears only after digitization, try a smaller ``alpha``. The functional API lets you examine both reconstructions from the same segments.

Fit the polygon
---------------

.. testcode::

   import numpy as np
   from fABBA import compress, digitize, inverse_compress, inverse_digitize, quantize

   x = np.sin(np.linspace(0, 12, 300)) + 0.1 * np.cos(np.linspace(0, 37, 300))
   pieces = np.asarray(compress(x, tol=0.01))
   polygon = np.asarray(inverse_compress(pieces, start=x[0]))
   print(pieces.shape, int(pieces[:, 0].sum()))

.. testoutput::

   (9, 3) 299

The nine segments span 299 intervals between 300 samples. Each row contains ``[length, increment, squared_error]``. Length counts intervals, increment is the last value minus the first, and squared error measures the deviation from the line through those endpoints. Adjacent segments share their boundary sample.

.. doctest::

   >>> np.allclose(polygon[[0, -1]], x[[0, -1]])
   True
   >>> np.isclose(pieces[:, 2].sum(), np.sum((x - polygon) ** 2)).item()
   True

Group segments and decode
-------------------------

``digitize`` uses the first two columns and returns an array of symbols and a :class:`~fABBA.Model`. The ordering of the symbols follows the original signal, even though the algorithm sorts the segments for grouping.

.. testcode::

   symbols, codebook = digitize(pieces, alpha=0.1, sorting="2-norm", scl=1)
   mean_pieces = inverse_digitize(symbols, codebook)
   integer_pieces = quantize(mean_pieces)
   decoded = np.asarray(inverse_compress(integer_pieces, start=x[0]))
   print(len(symbols), len(codebook.centers))

.. testoutput::

   9 8

Eight codebook entries describe nine segments, so one entry occurs twice. ``inverse_digitize`` returns a copy of the center row for each occurrence. A mean duration may be fractional. ``quantize`` rounds the cumulative endpoints to the nearest sample index, with ties rounded up, then takes differences to recover lengths.

.. doctest::

   >>> quantize([[1.5, 2], [1.5, -2]]).tolist()
   [[2.0, 2.0], [1.0, -2.0]]

Here the cumulative endpoints are 1.5 and 3.0. Rounding the endpoints gives lengths of 2 and 1, preserving all three intervals. Rounding both lengths independently to 2 would add an interval.

Compare the errors
------------------

.. testcode::

   def rmse(estimate):
       assert estimate.shape == x.shape
       return np.sqrt(np.mean((x - estimate) ** 2))

   print(f"Polygon RMSE   {rmse(polygon):.4f}")
   print(f"Symbolic RMSE  {rmse(decoded):.4f}")

.. testoutput::

   Polygon RMSE   0.0925
   Symbolic RMSE  0.0974

Both errors use the original series as the reference. Their difference measures the change in total RMSE. To measure the discrepancy between the two approximations directly, compare ``polygon`` with ``decoded``.

For the original univariate string, replacing every piece by its group mean preserves the total duration and increment up to roundoff. Editing the string changes how often each center occurs and can change both totals. Store the starting value and sample count with the :doc:`codebook <serialization>`.

The standalone functions default to ``compress(tol=0.5)`` and ``digitize(sorting="norm")``. The estimator defaults to ``tol=0.1`` and ``sorting="2-norm"``. Specify the same :doc:`parameters` when comparing the two interfaces.
