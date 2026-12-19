How fABBA processes a signal
============================

.. meta::
   :description: Follow a signal through input validation, polygonal compression, grouping and reconstruction in the Python and Cython implementations.

The univariate estimator and the :doc:`functional API <main_comp>` use the same grouping and reconstruction code. The estimator also retains the pieces, codebook, symbol sequence, starting value and sample count for later inspection.

From samples to symbols
-----------------------

1. **Input preparation.** ``_validation.py`` checks the shape, values and tolerances. The estimator converts the input to a floating-point copy and fills missing samples according to ``fillm``.
2. **Compression.** ``fabba.py`` selects a compiled routine from ``extmod/`` or the Python implementation in ``chainApproximation.py``. The result contains the length, increment and squared error of each line.
3. **Digitization.** ``digitization.py`` scales the two coordinates, groups the pieces in sorted order and computes the unscaled group means. The resulting :class:`~fABBA.Model` maps characters to those means.
4. **Reconstruction.** ``inverse_t.py`` looks up the center for each character, rounds cumulative endpoints and integrates the increments from the starting value. An unknown character raises ``ValueError``.

The :doc:`api_reference` lists the fitted attributes. See :doc:`serialization` for the data required to reconstruct a signal in another process.

Shared and partitioned series
-----------------------------

In univariate ``fABBA``, adjacent partitions share a boundary sample, so the pieces still describe one continuous path. A single starting value anchors the reconstruction. The partition count can change where segments begin and end.

In ``JABBA``, separate rows share an alphabet and keep their own starting values. When JABBA partitions a one-dimensional input, each chunk is an independent series, including any remainder samples. The decoder joins the reconstructed chunks. See :doc:`multivariate` for the shape conventions and :doc:`extension` for the quantized variants.

Native extensions
-----------------

Cython generates C files under ``build/cython`` from the ``.pyx`` sources. The compiler builds extensions for the target platform and interpreter. The Windows aggregation modules share their implementation with the other platforms while keeping their platform-specific module names. The :doc:`installation` guide explains how to identify the active backend.

Repository layout
-----------------

* ``fABBA/`` contains the Python package, Cython sources and datasets. The joint and quantized estimators live in ``fABBA/jabba/``.
* ``example/`` contains the four programs in :doc:`examples`.
* ``tests/`` and ``tools/`` contain numerical tests and wheel validation scripts.
* ``doc/source/`` contains the Sphinx pages and their images.
* ``exp/`` and ``paper/`` contain research experiments and publication files.
