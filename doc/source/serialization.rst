Save and restore a codebook
===========================

.. meta::
   :description: Export a univariate fABBA codebook, symbols and starting value to JSON, then reconstruct the signal in a new session without refitting.

A univariate reconstruction needs three items together. The **symbols** give the order of the segments, the **codebook** gives their durations and increments, and the **starting value** fixes the signal level. Save the sample count as a check, along with any timestamps, normalization statistics or units needed to interpret the result.

Create a JSON record
--------------------

.. testcode::

   import json
   from fABBA import __version__, fABBA

   x = [5, 6.1, 7, 6, 5, 6, 7, 5.9, 5]
   model = fABBA(tol=0.02, alpha=0.1, sorting="lexi", verbose=0)
   symbols = model.fit_transform(x)
   record = {
       "symbols": symbols,
       "start": model.start_,
       "codebook": model.parameters.to_dict(),
       "n_samples": model.n_samples_,
       "fabba_version": __version__,
   }
   text = json.dumps(record, ensure_ascii=False, allow_nan=False)

``to_dict()`` creates an independent dictionary. If you fitted with ``return_list=True``, use ``"".join(symbols)`` to turn the symbol array into a string. Preserve case and Unicode characters exactly.

To keep the record on disk, write the JSON string as UTF-8. The example assumes a new file named ``signal.json``.

.. code-block:: python

   from pathlib import Path

   path = Path("signal.json")
   path.write_text(text, encoding="utf-8")

Decode in a new session
-----------------------

Read the file with ``text = Path("signal.json").read_text(encoding="utf-8")`` after importing ``Path``, or reuse the JSON string above. A fresh estimator can decode with the explicit ``parameters`` argument.

.. testcode::

   import json
   from fABBA import Model, fABBA

   saved = json.loads(text)
   book = Model.from_dict(saved["codebook"])
   decoder = fABBA(verbose=0)
   y = decoder.inverse_transform(saved["symbols"], start=saved["start"], parameters=book)
   assert len(y) == saved["n_samples"]
   print(y)

.. testoutput::

   [5.0, 6.0, 7.0, 6.0, 5.0, 6.0, 7.0, 6.0, 5.0]

The restored codebook reproduces the same approximation. The record omits the residuals, so it cannot recover deviations from the fitted lines. To encode new observations with a fixed training codebook, use :doc:`JABBA.transform <multivariate>`. Calling ``fit`` again on the univariate estimator replaces its codebook.

Codebook fields
---------------

.. list-table::
   :header-rows: 1
   :widths: 27 73

   * - Field
     - Meaning
   * - ``schema_version``
     - The codebook format version, currently ``1``. The fABBA package version is recorded separately.
   * - ``centers``
     - Finite ``[length, increment]`` pairs in original units. Each length must be at least one interval.
   * - ``alphabets``
     - One unique character per center. Keep the rows and their labels in matching order.
   * - ``splist``
     - Optional aggregation diagnostics. The column layout depends on the implementation. Decoding uses the centers and alphabet.

``Model.from_dict`` rejects unsupported schema versions, invalid centers and inconsistent alphabets. An unknown character raises ``ValueError`` when decoding. If the decoded shape is unexpected, check that the entire string and its original codebook were saved together. JABBA, QABBA and XABBA use separate model types.

.. _storage-estimate:

Estimate storage
----------------

For a single univariate string, ``compute_storage`` estimates a size in bits using eight bits per symbol, plus the center coordinates and starting value. With the default 64-bit numerical fields, the example has four symbols, two pairs of coordinates and one starting value.

.. doctest::

   >>> from fABBA import compute_storage
   >>> compute_storage(symbols, model)
   352

This estimate excludes the alphabet mapping, diagnostics and file metadata. A Unicode character can take several bytes in UTF-8. For the actual JSON payload size in bytes, use ``len(text.encode("utf-8"))``. A short string can cost more to store than the original array once the codebook is included.

File example and pickle support
-------------------------------

The `JSON example program <https://github.com/nla-group/fABBA/blob/master/example/export_codebook.py>`_ writes a temporary file, records the fitting options and verifies that a fresh decoder returns the same values.

For existing pickle files, ``model.dump(path)`` saves only the codebook. ``model.load(path)`` returns it and ``model.load(path, replace=True)`` installs it on the estimator. Only load trusted pickle files because loading can execute code. Save the symbols and starting value separately.
