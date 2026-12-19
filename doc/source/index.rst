Symbolic time series approximation with fABBA
=============================================

.. meta::
   :description: Learn how fABBA converts time series into symbols, reconstructs numerical signals and shares a codebook across training and test data with JABBA.

**fABBA is a Python library for symbolic approximation of time series.** It represents a signal as a sequence of straight lines and gives similar lines the same symbol. The result is a string in which repeated shapes are easy to spot, count and compare.

.. figure:: images/abba.png
   :alt: A signal with several narrow dips and one prolonged drop. The letters a, b, c and d label intervals above the trace.
   :align: center
   :width: 100%

   Four symbols describe this signal. The short dips marked “c” recur across the right half of the trace. The long drop marked “d” occurs only once.

The library implements adaptive Brownian bridge-based aggregation (ABBA) and its variants. The ``fABBA`` estimator groups segments by a distance threshold, so the number of symbols emerges from the data. The ``ABBA`` estimator uses k-means when a target number of clusters is known.

Start with a task
-----------------

.. list-table::
   :header-rows: 1
   :widths: 45 55

   * - Task
     - Guide
   * - Encode a single series
     - :doc:`Install fABBA <installation>` and :doc:`decode a first string <quickstart>`.
   * - Reduce reconstruction error
     - :doc:`Inspect each stage <main_comp>` and :doc:`tune the parameters <parameters>`.
   * - Reconstruct a signal in a new session
     - :doc:`Save the symbols, codebook and start in JSON <serialization>`.
   * - Compare observations or channels
     - :doc:`Reuse a JABBA codebook <multivariate>` and :ref:`classify signals by symbol frequency <symbol-histograms>`.
   * - Change how segments are grouped
     - :doc:`Choose k-means, a custom estimator or a quantized codebook <extension>`.

How the representation works
----------------------------

1. **Compression** fits a line between two samples and extends it while the error stays within the tolerance. Each segment records a duration, a change in value and a squared error.
2. **Digitization** groups the duration and change pairs. The univariate ``fABBA`` estimator stores the mean pair for each group in a codebook and writes one symbol per segment in time order.
3. **Reconstruction** looks up each symbol, rounds segment boundaries to sample indices and adds the changes to the starting value. Both fitting the lines and sharing codebook entries can introduce error.

The **string length** counts segments. The **alphabet size** counts distinct segment types. To measure storage, include the codebook, starting values and any metadata in the :ref:`size calculation <storage-estimate>`. To compare two strings, use a common codebook and choose a distance appropriate to the task. An edit to one symbol can change the timing or amplitude of all later samples.

.. toctree::
   :hidden:
   :maxdepth: 2
   :caption: User guide

   installation
   quickstart
   main_comp
   parameters
   serialization
   multivariate
   extension
   examples

.. toctree::
   :hidden:
   :maxdepth: 2
   :caption: Reference

   api_reference
   architecture
   testing
   releasing
   license
   contact

Project and citation
--------------------

The :doc:`api_reference` lists the public calls and their return values. The `source repository <https://github.com/nla-group/fABBA>`_ includes :doc:`examples`, tests and the `change log <https://github.com/nla-group/fABBA/blob/master/CHANGELOG.md>`_. See :doc:`contact` for bug reports and research questions.

To cite the software, use X. Chen and S. Güttel (2024), `fABBA: A Python library for the fast symbolic approximation of time series <https://doi.org/10.21105/joss.06294>`_, *Journal of Open Source Software*, 9(95), 6294. The `method paper <https://doi.org/10.1145/3532622>`_ describes the aggregation algorithm. The repository provides `BibTeX entries for the methods <https://github.com/nla-group/fABBA/blob/master/CITATION.bib>`_.
