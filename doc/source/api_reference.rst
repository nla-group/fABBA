API reference
=============

.. meta::
   :description: Look up the fABBA, ABBA and JABBA estimators, their fitted attributes, codebook methods, and functions for compression and reconstruction.

.. py:module:: fABBA

Import the estimators and functions from ``fABBA``. The :doc:`quickstart` shows the shortest path from a vector to a string and back. The :doc:`parameters` guide covers units, defaults and input validation.

Univariate estimator
--------------------

.. py:class:: fABBA(tol=0.1, alpha=0.5, sorting="2-norm", scl=1, verbose=1, partition_rate=None, partition=None, fillna="ffill", max_len=-1, return_list=False, n_jobs=1)

   Fit straight segments to one real series and group them by duration and increment. Set ``verbose=0`` to disable progress logging. Use ``fillm`` on the methods below for missing values. The constructor option ``fillna`` applies to the partition helper.

   .. py:method:: fit(series, fillm="bfill", alphabet_set=0)

      Learn a new codebook, store the fitted attributes and return the estimator. The input must contain at least two samples. A new fit replaces the previous codebook.

   .. py:method:: fit_transform(series, fillm="bfill", alphabet_set=0)

      Fit and return the symbols in time order. The default result is a string. With ``return_list=True`` the result is a one-dimensional NumPy array of characters.

   .. py:method:: inverse_transform(string, start=0, parameters=None)

      Return a list of reconstructed values. Supply the original start and either the fitted codebook or an explicit :class:`Model` via ``parameters``. An empty string yields ``[start]``. An unknown symbol raises ``ValueError``.

   .. py:method:: compress(series, fillm="bfill")

      Return rows of ``[length, increment, squared_error]`` using the estimator's tolerance, length limit and partition settings.

   .. py:method:: digitize(pieces, alphabet_set=0)

      Return a symbol array and a :class:`Model` using the estimator's grouping settings. Calling this method alone leaves the fitted codebook unchanged.

   .. py:method:: print_parameters()

      Print one line per symbol with its mean duration and increment.

   .. py:method:: dump(file=None)

      Write the fitted codebook to a pickle file. The default filename is ``parameters``.

   .. py:method:: load(file=None, replace=False)

      Read a trusted pickle file and return the codebook. With ``replace=True``, install it on the estimator and return ``None``. For JSON exchange, see :doc:`serialization`.

Fitted attributes
^^^^^^^^^^^^^^^^^

.. list-table::
   :header-rows: 1
   :widths: 36 64

   * - Attribute
     - Value after fitting
   * - ``string_``
     - One character per segment, as a string or array.
   * - ``pieces_``
     - A matrix of shape ``(n_segments, 3)`` before grouping.
   * - ``start_``
     - The first value after missing samples have been filled.
   * - ``n_samples_``
     - The original number of samples.
   * - ``parameters.centers``
     - A matrix of shape ``(n_symbols, 2)`` containing mean lengths and increments.
   * - ``parameters.alphabets``
     - The character for each center, in the same row order.

Custom alphabets
^^^^^^^^^^^^^^^^

``alphabet_set=0`` starts with ``A, a, B, b``. The value ``1`` places uppercase letters first. For more than 52 groups the built-in alphabets switch to consecutive Unicode characters starting at ``!``. A custom list must have at least one unique single-character string for every group. The list changes the labels, leaving the number of groups unchanged.

.. doctest::

   >>> from fABBA import fABBA
   >>> model = fABBA(tol=0, alpha=0, sorting="lexi", verbose=0)
   >>> model.fit_transform([0, 1, 0, 1, 0], alphabet_set=["D", "U"])
   'UDUD'
   >>> model.inverse_transform("UD")
   [0.0, 1.0, 0.0]

Portable codebook
-----------------

.. autoclass:: Model
   :members: to_dict, from_dict

Functional pipeline
-------------------

These functions can be composed without fitting an estimator. See :doc:`main_comp` for the two reconstruction paths. The defaults for ``tol`` and ``sorting`` differ from those of :class:`fABBA`.

.. py:function:: compress(series, tol=0.5, max_len=-1, fillm="bfill")

   Return the polygonal segments. Each row holds duration in intervals, change in value and summed squared error.

.. py:function:: digitize(pieces, alpha=0.5, sorting="norm", scl=1, alphabet_set=0)

   Group the first two columns of a nonempty piece matrix. Return ``(symbol_array, codebook)``.

.. py:function:: inverse_digitize(strings, parameters)

   Look up each symbol in the supplied codebook and return a copy of the two-column center rows in sequence order.

.. py:function:: quantize(pieces)

   Round cumulative segment boundaries to sample indices. Return a new two-column array with integer-valued lengths. This step preserves the rounded total duration.

.. py:function:: inverse_compress(pieces, start)

   Reconstruct a list of samples from nonempty pieces and a finite starting value. Lengths must be positive integers. Apply :func:`quantize` to fractional durations first.

.. py:function:: fillna(series, method="zero")

   Return a copy of a one-dimensional series after filling NaNs. See :ref:`missing-values` for the five methods and their boundary behavior.

Other clustering estimators
---------------------------

.. py:class:: ABBA(tol=0.1, k=2, scl=1, verbose=1, max_len=-1)

   Cluster a single series with k-means. Set ``k`` to the desired number of clusters and keep the original starting value for decoding.

.. py:class:: ABBAbase(clustering, tol=0.1, scl=1, verbose=1, max_len=-1)

   Use an estimator that implements ``fit_predict``. Both classes expose ``fit``, ``fit_transform`` and ``inverse_transform``. See :doc:`extension` for examples.

Shared codebooks
----------------

.. py:class:: JABBA(tol=0.2, init="agg", k=2, r=0.5, alpha=None, sorting="norm", scl=1, max_iter=10, partition_rate=None, partition=None, max_len=inf, verbose=1, random_state=2022, eta=None, fillna="ffill", last_dim=True, auto_digitize=False, trim_method="keep_ends")

   Learn a codebook from several series. The following returns describe two-dimensional input with one series per row. See :doc:`multivariate` for other shapes.

   .. py:method:: fit(series, n_jobs=-1, alphabet_set=0)

      Learn the shared codebook, record the training starts in ``start_set`` and return the estimator.

   .. py:method:: fit_transform(series, n_jobs=-1, alphabet_set=0, return_start_set=False)

      Fit and return a list of symbol sequences. With ``return_start_set=True``, return ``(sequences, starts)``.

   .. py:method:: transform(series, n_jobs=-1)

      Encode new rows using the fitted centers. Return ``(sequences, starts)`` without changing the codebook.

   .. py:method:: inverse_transform(string_sequences, start_set=None, n_jobs=1)

      Return one reconstruction per row. Pass the starts returned by ``transform`` for new data. The default uses the training starts.

:ref:`QABBA and XABBA <quantized-codebooks>` use the same training and transformation pattern with additional ``bits_for_len`` and ``bits_for_inc`` options. Their quantizers must stay with the matching fitted codebook.

Datasets, images and storage
----------------------------

.. py:function:: loadData(name="Beef")

   Return the training and test arrays for a :ref:`bundled dataset <bundled-datasets>`.

.. py:function:: load_images()

   Read example images from ``samples/img`` in the working directory. If it is absent or empty, the helper attempts to download the samples.

.. py:function:: image_compress(fabba, data, adjust=True)

   Fit on a flattened array and return its symbols. The estimator records the image shape and first value. With ``adjust=True`` it also standardizes the values and records the mean and scale.

.. py:function:: image_decompress(fabba, string)

   Decode with the same fitted estimator and return a reshaped ``uint8`` array. See :ref:`image-helpers`.

.. py:function:: compute_storage(strings, abba, bits_for_len=64, bits_for_inc=64, bits_for_sz=64, bits_for_ts=64)

   Estimate storage in bits for symbols and a fitted model. A univariate string uses eight bits per symbol plus the requested widths for the centers and start. See :ref:`storage-estimate` for an example and limitations.
