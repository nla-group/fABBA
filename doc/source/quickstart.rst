Encode and reconstruct a signal
===============================

.. meta::
   :description: Fit fABBA to a short signal, interpret each symbol, reconstruct the signal from its starting value and measure the approximation error.

After :doc:`installation`, try a series with two similar peaks. The input can be a Python list or a NumPy vector of at least two real samples. fABBA measures time in sample intervals. For irregular observations, choose a sampling grid before fitting if elapsed time matters.

Read a symbol string
--------------------

.. testcode::

   import numpy as np
   from fABBA import fABBA

   x = np.array([5, 6.1, 7, 6, 5, 6, 7, 5.9, 5])
   model = fABBA(tol=0.02, alpha=0.1, sorting="lexi", verbose=0)
   symbols = model.fit_transform(x)
   print(symbols)
   model.print_parameters()

.. testoutput::

   aAaA
   A: length=2, increment=-2
   a: length=2, increment=2

Read the string from left to right. The first ``a`` takes the signal from 5 to 7 in two intervals. The following ``A`` takes it back to 5. The pair occurs twice. The alphabet is case-sensitive, and these particular meanings come from this fit.

The codebook has one row for each distinct character. The array ``model.pieces_`` has one row for each occurrence, in time order. For the first segment, the line goes through 6.0 at the middle sample, so the observed value of 6.1 contributes a squared error of 0.01.

.. doctest::

   >>> book = dict(zip(model.parameters.alphabets, model.parameters.centers))
   >>> book[symbols[0]].tolist()
   [2.0, 2.0]
   >>> model.pieces_[0].round(3).tolist()
   [2.0, 2.0, 0.01]
   >>> len(symbols), len(book), int(model.pieces_[:, 0].sum())
   (4, 2, 8)

Reconstruct the values
----------------------

Use ``model.start_`` to restore the starting level. The default ``start=0`` would shift this entire signal down by 5. If the series starts with a missing value, ``start_`` contains the value after :ref:`filling missing samples <missing-values>`.

.. doctest::

   >>> decoded = np.asarray(model.inverse_transform(symbols, start=model.start_))
   >>> decoded.tolist()
   [5.0, 6.0, 7.0, 6.0, 5.0, 6.0, 7.0, 6.0, 5.0]
   >>> decoded.shape == x.shape
   True
   >>> rmse = np.sqrt(np.mean((x - decoded) ** 2))
   >>> print(f"{rmse:.4f}")
   0.0471

Only two samples changed, each by 0.1. The root mean squared error (RMSE) is expressed in the original signal units. The :doc:`parameters` guide explains why ``tol`` and RMSE have different units.

Try a longer signal
-------------------

A smooth periodic signal makes the trade-off between detail and string length visible. This example uses 1,000 samples and reports the total number of segments and the number of distinct segment types.

.. testcode::

   wave = np.sin(0.05 * np.arange(1000))
   periodic = fABBA(tol=0.1, alpha=0.1, verbose=0)
   pattern = periodic.fit_transform(wave)
   estimate = periodic.inverse_transform(pattern, start=periodic.start_)
   print(len(wave), len(pattern), len(periodic.parameters.centers))

.. testoutput::

   1000 17 5

Plot the signal and its approximation with Matplotlib.

.. code-block:: python

   import matplotlib.pyplot as plt

   plt.plot(wave, label="time series")
   plt.plot(estimate, label="reconstruction")
   plt.xlabel("Sample index")
   plt.ylabel("Value")
   plt.legend()
   plt.show()

.. image:: images/demo.png
   :alt: The reconstructed sine wave follows each cycle with straight segments and lower peaks.
   :align: center

To find where the error enters, :doc:`compare the polygon with the final reconstruction <main_comp>`. To use the result in a new Python session, :doc:`save the fitted codebook <serialization>`. To encode another series with the same symbol meanings, :doc:`fit JABBA on the training set <multivariate>`.
