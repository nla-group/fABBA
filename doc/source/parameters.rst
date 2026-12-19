Choose the approximation parameters
===================================

.. meta::
   :description: Tune tol, alpha, scl and max_len for fABBA, interpret squared error, handle missing samples and control partitioned compression.

For a single series, choose how closely the straight lines should follow the data first. Then decide how many different lines can share a symbol. The string length and the alphabet size answer different questions.

.. list-table:: Settings for the univariate fABBA estimator
   :header-rows: 1
   :widths: 20 17 63

   * - Parameter
     - Default
     - Effect
   * - ``tol``
     - ``0.1``
     - Limits the squared error of each segment. Smaller values usually give more segments.
   * - ``alpha``
     - ``0.5``
     - Sets the grouping radius in scaled coordinates. Smaller values usually give more distinct symbols.
   * - ``scl``
     - ``1``
     - Weights duration relative to increment during grouping. Zero ignores duration when assigning groups.
   * - ``sorting``
     - ``"2-norm"``
     - Orders pieces before grouping. Choices are ``"lexi"``, ``"1-norm"``, ``"2-norm"``, ``"norm"`` and ``"pca"``.
   * - ``max_len``
     - ``-1``
     - Caps the number of sample intervals per segment. Use ``-1`` for no cap or a positive integer. A cap of 1 gives first differences.

The univariate estimator accepts finite, nonnegative values for ``tol``, ``alpha`` and ``scl``. :doc:`JABBA <multivariate>` has different defaults and requires positive tolerances when specified.

Compression tolerance
---------------------

For a candidate segment starting at sample :math:`s` and spanning :math:`L` intervals, let :math:`\widehat{x}` be the line through the endpoints. The compressor extends a segment while the length limit holds and

.. math::

   E = \sum_{j=0}^{L}(x_{s+j}-\widehat{x}_{s+j})^2 \leq \mathrm{tol}(L-1) + \epsilon.

The endpoints lie on the line, leaving :math:`L-1` interior samples. The term :math:`\epsilon` allows for floating-point roundoff. With ``tol=0.01``, a segment spanning 11 intervals has ten interior samples and a squared-error budget of 0.1. Individual residuals can differ in size.

The tolerance is in squared signal units. Multiplying the signal by :math:`c` calls for multiplying ``tol`` by :math:`c^2` to keep a comparable error budget. For example, converting metres to centimetres multiplies the tolerance by 10,000. If you normalize a signal, save its mean and scale to restore the original units.

This bound applies to the polygon. Grouping pieces and rounding durations can change the final reconstruction, so measure the end-to-end RMSE separately.

Grouping and scaling
--------------------

The digitizer divides each feature by its standard deviation and multiplies the scaled duration by ``scl``. A constant column uses a divisor of one. Increasing ``scl`` makes a duration difference more influential. With ``scl=0``, short and long rises of the same height can share a symbol.

The first unassigned piece in sorted order starts a group. Nearby pieces join it according to ``alpha``. The codebook stores the group means in the original units, including duration even when ``scl=0``. Changing ``sorting`` can change the groups and their labels.

Vary one setting at a time
--------------------------

The following example keeps the same nine segments throughout. Each row reports the radius, the number of codebook entries and the final RMSE.

.. testcode::

   import numpy as np
   from fABBA import fABBA

   x = np.sin(np.linspace(0, 12, 300)) + 0.1 * np.cos(np.linspace(0, 37, 300))
   for radius in (0.5, 0.1, 0.01):
       model = fABBA(tol=0.01, alpha=radius, verbose=0)
       symbols = model.fit_transform(x)
       y = model.inverse_transform(symbols, start=model.start_)
       error = np.sqrt(np.mean((x - y) ** 2))
       print(f"{radius:.2f}  {len(model.parameters.centers)}  {error:.4f}")

.. testoutput::

   0.50  7  0.2979
   0.10  8  0.0974
   0.01  9  0.0925

For this signal, an eighth symbol reduces the error substantially. The ninth gives each segment its own entry, matching the :doc:`polygonal reconstruction <main_comp>`. Other inputs can respond differently because changing a boundary or a group can affect subsequent assignments. For a numerical check on small inputs, ``tol=0`` and ``alpha=0`` should recover the signal to floating-point accuracy.

.. _missing-values:

Missing values and input shape
------------------------------

Pass a one-dimensional real sequence of at least two samples. The univariate estimator also accepts a single row or column. For several rows, use :doc:`multivariate`. Infinity and complex values are invalid.

Use ``fillm`` on ``fit``, ``fit_transform`` or ``compress``. The default is ``"bfill"``. Filling works on a copy. The standalone ``fillna`` helper defaults to ``method="zero"``.

.. doctest::

   >>> from fABBA import fillna
   >>> values = [np.nan, 2, np.nan, 3, np.nan]
   >>> fillna(values, method="bfill").tolist()
   [2.0, 2.0, 3.0, 3.0, 0.0]
   >>> fillna(values, method="ffill").tolist()
   [0.0, 2.0, 2.0, 3.0, 3.0]

Backward filling uses the next observed value and fills trailing gaps with zero. Forward filling uses the previous value and fills leading gaps with zero. The other choices are ``"zero"``, ``"mean"`` and ``"median"``. Mean and median require at least one observation. Method names are case-insensitive. Use ``model.start_`` after fitting to recover the filled starting value.

Partitioned compression
-----------------------

With ``fABBA(partition=4, n_jobs=2)``, two workers process four chunks. Adjacent chunks share an endpoint and the final chunk includes any remainder. Splitting the signal forces extra boundaries, which can affect the string and the error.

An explicit ``partition`` sets the chunk count, capped at the number of intervals. Alternatively, a positive ``partition_rate`` derives the count from the number of workers and :math:`\exp(1/\mathrm{partition\_rate})`. With neither option set, the estimator compresses the entire series in one pass. For partitioned runs, use ``n_jobs=-1`` for the available CPUs or a positive integer for the worker count.
