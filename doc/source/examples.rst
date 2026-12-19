Examples and datasets
=====================

.. meta::
   :description: Run four offline fABBA examples, read reconstruction errors, classify signals with JABBA, load bundled datasets and locate the research experiments.

The `example programs <https://github.com/nla-group/fABBA/tree/master/example>`_ generate their own data and print numerical results. Install the package, then run the commands from the repository root. Each program runs independently without a network connection or plot window.

.. code-block:: bash

   python example/toy_models.py
   python example/tolerance_sweep.py
   python example/shared_codebook.py
   python example/export_codebook.py

Compare five signals
--------------------

A constant signal and a straight trend each need only one line. A step needs two flat pieces and one transition. Adding noise to a smooth wave tends to break long lines into many short pieces.

.. list-table:: Sample results for 240 samples per signal, tol = 0.001 and alpha = 0.05
   :header-rows: 1
   :widths: 40 20 20 20

   * - Signal
     - Segments
     - Alphabet
     - RMSE
   * - Constant
     - 1
     - 1
     - 0.00000
   * - Linear trend
     - 1
     - 1
     - 0.00000
   * - Periodic
     - 17
     - 12
     - 0.03385
   * - Step
     - 3
     - 2
     - 0.00000
   * - Noisy periodic
     - 141
     - 82
     - 0.01987

The noisy example has a lower reconstruction error than the smooth wave in this run, but it uses many more segments. Its error measures agreement with the noisy input. To evaluate denoising, use a clean reference.

.. literalinclude:: ../../example/toy_models.py
   :language: python

Compare the two errors
----------------------

The first RMSE column measures the straight lines before grouping. The second measures the decoded symbols. At ``tol=0.01`` and ``alpha=0.1`` the script produces nine segments and eight codebook entries, with errors of about 0.0925 and 0.0974. The :doc:`parameters` guide varies the radius alone on the same signal.

.. literalinclude:: ../../example/tolerance_sweep.py
   :language: python

.. _symbol-histograms:

Classify signals by symbol frequency
------------------------------------

The next example separates low and high frequencies using one :doc:`JABBA codebook <multivariate>`. For each signal, it counts the occurrences of each training symbol and divides by the total number of symbols. Every histogram uses the same column order. The nearest training histogram supplies the predicted class.

The two queries differ in phase from the training signals. The example predicts ``[0, 1]`` for the low and high frequencies. Histograms discard order, so a rise followed by a fall has the same counts as a fall followed by a rise. When order matters, count consecutive pairs of symbols as features.

.. literalinclude:: ../../example/shared_codebook.py
   :language: python

Export a signal to JSON
-----------------------

``example/export_codebook.py`` writes the representation to a temporary directory and checks the result with a new decoder. See :doc:`serialization` for the file contents and a version that saves a persistent copy.

.. literalinclude:: ../../example/export_codebook.py
   :language: python

.. _bundled-datasets:

Bundled datasets
----------------

``loadData(name)`` reads the training and test signals from the installed package. It returns two arrays of observations without class labels. Dataset names are case-sensitive.

.. doctest::

   >>> from fABBA import loadData
   >>> train, test = loadData("Beef")
   >>> train.shape, test.shape
   ((30, 470), (30, 470))
   >>> train, test = loadData("BasicMotions")
   >>> train.shape, test.shape
   ((40, 6, 100), (40, 6, 100))

``Beef`` contains one series per row. In ``BasicMotions``, the axes are observations, channels and samples. Other bundled datasets are ``AtrialFibrillation``, ``CharacterTrajectories``, ``Epilepsy``, ``JapaneseVowels``, ``LSST``, ``NATOPS`` and ``UWaveGestureLibrary``. The ARFF loader replaces missing values with zeros during conversion.

For additional datasets, see the `UCR and UEA archives <https://www.timeseriesclassification.com/>`_ and the `UCI Machine Learning Repository <https://archive.ics.uci.edu/datasets>`_. For two-dimensional images, see :ref:`image-helpers`.

Research experiments
--------------------

The `experiments <https://github.com/nla-group/fABBA/tree/master/exp>`_ for `An efficient aggregation method for the symbolic representation of temporal data <https://doi.org/10.1145/3532622>`_ use a separate historical environment with ``numpy>=1.19,<1.20``. Keep this environment separate from the current package, which requires NumPy 1.24 or later.

Some scripts also need the `UCR Archive 2018 <https://www.cs.ucr.edu/~eamonn/time_series_data_2018/>`_, Matplotlib, scikit-learn, pandas, tqdm and tslearn. With Cython and a C compiler installed in the experimental environment, build the modules from the repository root.

.. code-block:: bash

   cd exp/src
   python setup.py build_ext --inplace

These modules belong to the research scripts. The four examples above use the installed Python package.
