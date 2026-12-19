Architecture
============

Public flow
-----------

.. code-block:: text

   raw series
      | _validation.py + fillna: shape, finite values, copied input
      v
   fabba.py: estimator orchestration and fitted attributes
      | compression dispatch
      +--> extmod/*.pyx: compiled polygonal approximation
      +--> chainApproximation.py: Python fallback
      v
   digitization.py: shared scaling, aggregation, centers, symbols
      | fabba_agg / separate aggregation backends
      v
   Model: centers + alphabets + aggregation diagnostics
      | inverse_t.py: validated decoding and cumulative length rounding
      v
   reconstructed numerical series

``fABBA.fabba.fABBA`` owns configuration and fitted state. Its digitization
method delegates to the functional implementation so both APIs use the same
normalization, grouping and model class. ``Model`` remains importable from its
historical module to support existing pickle references. ``inverse_t.py`` is
the shared public univariate reconstruction path.

``fABBA.jabba`` implements joint and quantized approximations. Decode each
sequence with the same model variant and codebook used to encode it.

Source layout
-------------

* ``fABBA/`` contains the Python modules, Cython sources and example datasets.
* ``tests/`` contains the numerical regression tests.
* ``example/`` contains the programs used in the :doc:`examples` guide.
* ``doc/source/`` contains the Sphinx documentation.
* ``exp/`` and ``paper/`` contain the research experiments and publication files.

Native extensions
-----------------

Cython generates C files under ``build/cython`` from the ``.pyx`` sources.
The compiler builds the extensions for the target platform and interpreter.
The Windows aggregation modules share their implementation with the other
platforms. They keep their existing module names for import compatibility.
See :doc:`installation` for compiler requirements and NumPy integer types.

Validation and reconstruction
-----------------------------

The univariate estimator requires at least two samples and rejects infinity,
ambiguous matrices and invalid tolerances. Both ``tol`` and ``alpha`` accept
zero. Custom alphabets must contain unique single characters. An unknown
symbol raises ``ValueError`` during decoding.

NaN filling and length quantization leave the input arrays unchanged.
Univariate reconstruction rounds cumulative lengths to the sample grid.
The fitted estimator exposes the polygonal pieces in ``pieces_``, the initial
value in ``start_`` and the sample count in ``n_samples_``. See
:doc:`serialization` for codebook export and import.

Partitioned fABBA overlaps neighboring partitions at their shared endpoint
to preserve all intervals. JABBA treats chunks of a single series as
independent signals and records a starting value for each one. Both methods
include the final partial partition.
