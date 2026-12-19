Share a codebook with JABBA
===========================

.. meta::
   :description: Fit JABBA on training series, transform test rows with a shared alphabet, handle multichannel data and check decoded lengths.

Use ``JABBA`` when a symbol must have the same meaning across signals. For example, a classifier that counts rising segments needs the same definition of a rise for every observation. Fitting a separate ``fABBA`` model to each row can assign the same character to different shapes.

Fit on training data
--------------------

Use a rectangular array with shape ``(n_series, n_samples)`` and at least two samples per row. The bundled Beef dataset has 30 rows in each split. Each row is a separate signal with 470 samples.

.. testcode::

   import numpy as np
   from fABBA import JABBA, loadData

   train, test = loadData("Beef")
   model = JABBA(tol=0.0005, init="agg", alpha=0.1, verbose=0)
   train_symbols = model.fit_transform(train, n_jobs=1)
   print(train.shape, test.shape)
   print(len(train_symbols), len(model.start_set))

.. testoutput::

   (30, 470) (30, 470)
   30 30

Training compresses each series separately, then groups pieces pooled across rows. With ``init="agg"``, each group uses its first selected piece as its representative. An explicit positive ``alpha`` fixes the grouping radius. With ``alpha=None``, JABBA chooses the radius during fitting. Use ``init="kmeans"`` and ``k`` to request a cluster count.

Encode and decode new rows
--------------------------

``transform`` assigns each new piece to the nearest stored center by Euclidean distance in length and increment. It returns the symbol sequences and one starting value per row. Keep both in the same order, including when selecting a subset of the rows.

.. testcode::

   centers = model.parameters.centers.copy()
   test_symbols, starts = model.transform(test, n_jobs=1)
   decoded = model.inverse_transform(test_symbols, start_set=starts, n_jobs=1)
   np.testing.assert_array_equal(model.parameters.centers, centers)
   np.testing.assert_allclose([row[0] for row in decoded], test[:, 0])
   print(len(test_symbols), len(starts), len(decoded))

.. testoutput::

   30 30 30

Omitting ``start_set`` uses the training starts. When the two splits have the same number of rows, that can silently shift the reconstructed test signals. For training data, ``model.inverse_transform(train_symbols)`` uses the matching starts. Set ``return_start_set=True`` in ``fit_transform`` to get the training starts explicitly.

Check the time axis
-------------------

A representative can have a different duration from the piece it replaces. For two-dimensional input, even rows of equal input length can decode to different lengths. Check each row before stacking the output or calculating pointwise errors.

.. testcode::

   lengths = np.array([len(row) for row in decoded])
   different = np.flatnonzero(lengths != test.shape[1])
   print("Rows with a different length", different.size)
   print("Decoded length range", lengths.min(), lengths.max())

.. testoutput::

   Rows with a different length 15
   Decoded length range 468 473

In this example, half of the 30 test rows change length. The array ``different`` contains their row indices.

If exact sample alignment matters, preserve the original time grid and decide how to align the reconstructions before scoring. A symbol histogram only needs the sequences. Use ``model.parameters.alphabets`` as the common column order and divide each row of counts by its number of symbols. The :ref:`classification example <symbol-histograms>` implements this approach.

Multichannel observations
-------------------------

In ``BasicMotions`` the axes are observation, channel and time. Select one observation to treat its six channels as six rows. If an array has shape ``(n_samples, n_channels)``, transpose it first.

.. doctest::

   >>> motions, _ = loadData("BasicMotions")
   >>> motions.shape
   (40, 6, 100)
   >>> channels = motions[0]
   >>> channels.shape
   (6, 100)
   >>> joint = JABBA(tol=0.01, alpha=0.1, verbose=0)
   >>> sequences = joint.fit_transform(channels, n_jobs=1)
   >>> len(sequences)
   6

To share one codebook across all observations and channels, reshape the training set to ``motions.reshape(-1, motions.shape[-1])``. Keep the original observation and channel indices with each row. Split by observation before reshaping so channels from the same observation stay together.

For a three-dimensional input with ``last_dim=True``, JABBA groups the output sequences by observation and keeps the starts in a flat list. Reconstruction pads or trims the rows to restore the training time dimension. With the default ``trim_method="keep_ends"``, trimming preserves both endpoints and padding repeats the final sample. Use explicit two-dimensional rows to inspect the unadjusted lengths.

Missing samples and parallelism
-------------------------------

For vectors and matrices, ``JABBA(fillna="ffill")`` fills missing samples within each series by default. Higher-dimensional arrays must be finite before fitting or transforming. See :ref:`missing-values` for the filling methods.

Pass ``n_jobs`` to the methods. With two-dimensional input, workers process separate rows. With one-dimensional input, JABBA can split the signal into independent chunks, each with a separate starting value. Use ``n_jobs=1`` with the default partition settings to keep one continuous series. Changing chunk boundaries can alter the result.
