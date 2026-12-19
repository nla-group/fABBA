Clustering, quantization and images
===================================

.. meta::
   :description: Choose k-means with ABBA, supply a custom clusterer to ABBAbase, compare QABBA and XABBA codebooks, or approximate an 8-bit image.

The univariate ``fABBA`` estimator lets the data and grouping radius determine the alphabet size. Use ``ABBA`` for a requested cluster count or ``ABBAbase`` to change the clustering algorithm. For a shared alphabet across series, see :doc:`multivariate`.

K-means
-------

``ABBA`` clusters the scaled length and increment pairs with k-means. Choose ``k`` no larger than the number of pieces. If several pieces are identical, the number of distinct shapes can be smaller still.

.. testcode::

   import numpy as np
   from fABBA import ABBA

   x = np.array([0., 1., 0., 1., 0.])
   model = ABBA(tol=0.001, k=2, max_len=1, verbose=0)
   symbols = model.fit_transform(x)
   y = model.inverse_transform(symbols, start=x[0])
   print(len(symbols), len(model.parameters.centers))
   np.testing.assert_allclose(y, x)

.. testoutput::

   4 2

Here ``max_len=1`` produces four one-interval pieces. Only two increments occur, +1 and −1. The two centers therefore suffice for exact reconstruction of this example. For ``ABBA`` and ``ABBAbase``, retain the starting value separately.

Custom clustering
-----------------

Pass an estimator whose ``fit_predict`` method accepts a matrix of scaled pieces and returns one cluster label per row. The columns are duration and increment. ``ABBAbase`` computes the mean of each group in the original units and assigns the labels to symbols.

.. testcode::

   import numpy as np
   from sklearn.cluster import AgglomerativeClustering
   from fABBA import ABBAbase

   x = np.sin(0.05 * np.arange(1000))
   clustering = AgglomerativeClustering(n_clusters=5)
   custom = ABBAbase(clustering=clustering, tol=0.1, verbose=0)
   symbols = custom.fit_transform(x)
   y = custom.inverse_transform(symbols, start=x[0])
   print(len(custom.parameters.centers), len(y))

.. testoutput::

   5 1000

.. _quantized-codebooks:

Quantized codebooks
-------------------

Both ``QABBA`` and ``XABBA`` quantize the two coordinates of a shared codebook. The meaning of the second coordinate differs.

.. list-table::
   :header-rows: 1
   :widths: 18 28 54

   * - Estimator
     - Second coordinate
     - Reconstruction
   * - ``QABBA``
     - Change in value
     - Add each decoded increment to the previous endpoint.
   * - ``XABBA``
     - Endpoint value
     - Interpolate from the previous endpoint to the decoded value.

The `QABBA paper <https://arxiv.org/abs/2411.15209v4>`_ analyzes how integer quantization affects reconstruction error. The `LLM-ABBA paper <https://doi.org/10.1109/TSP.2026.3662011>`_ explains how encoding endpoints can limit drift when decoding predicted symbols.

For example, a piece that rises from 5 to 7 has second coordinate 2 in QABBA and 7 in XABBA before quantization. In both constructors, ``bits_for_len`` controls duration precision and ``bits_for_inc`` controls the second coordinate. Their defaults are 8 and 16 bits respectively.

.. testcode::

   import numpy as np
   from fABBA import QABBA, XABBA, loadData

   train, test = loadData("Beef")
   for method in (QABBA, XABBA):
       model = method(tol=0.0005, alpha=0.1, bits_for_len=8, bits_for_inc=16, verbose=0)
       training = model.fit_transform(train, n_jobs=1)
       sequences, starts = model.transform(test, n_jobs=1)
       decoded = model.inverse_transform(sequences, start_set=starts, n_jobs=1)
       assert all(np.isfinite(row).all() for row in decoded)
       print(method.__name__, len(training), len(decoded))

.. testoutput::

   QABBA 30 30
   XABBA 30 30

The quantizers use NumPy integer types for widths of 8, 16, 32 and 64 bits and simulate other widths with 64-bit integers. The bit settings describe precision. To measure memory or file size, include the actual arrays, scales, offsets and metadata. Keep the fitted estimator for decoding because the univariate :doc:`JSON codebook <serialization>` omits the quantizers.

.. _image-helpers:

Image helpers
-------------

``image_compress`` flattens an image in array order and fits a univariate model. By default it standardizes the flattened values first. The fitted model holds the shape, first sample and normalization statistics. Decoding reverses the scaling, rounds the values and returns a ``uint8`` array.

.. testcode::

   import numpy as np
   from fABBA import fABBA, image_compress, image_decompress

   image = np.tile(np.arange(32, dtype=np.uint8), (16, 1))
   codec = fABBA(tol=0.01, alpha=0.1, verbose=0)
   symbols = image_compress(codec, image)
   restored = image_decompress(codec, symbols)
   print(restored.shape, restored.dtype)

.. testoutput::

   (16, 32) uint8

To try a photograph, run the following example from the repository root with Pillow and Matplotlib installed. The helper ``load_images()`` reads ``samples/img`` in the working directory and attempts to download the examples if that directory is missing or empty.

.. code-block:: python

   import matplotlib.pyplot as plt
   import numpy as np
   from PIL import Image
   from fABBA import fABBA, image_compress, image_decompress, load_images

   photo = np.asarray(Image.fromarray(load_images()[0]).resize((100, 100)))
   codec = fABBA(tol=0.1, alpha=0.01, verbose=0)
   symbols = image_compress(codec, photo)
   restored = image_decompress(codec, symbols)

   fig, axes = plt.subplots(1, 2)
   axes[0].imshow(photo)
   axes[1].imshow(restored)
   plt.show()

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Original
     - Reconstruction
   * - .. image:: images/img.png
          :alt: Original photograph of a dog.
     - .. image:: images/inverse_img.png
          :alt: Reconstructed photograph with a visible loss of fine fur detail.

The conversion to ``uint8`` can change values outside the 8-bit range. For floating-point measurements, use the :doc:`numerical pipeline <main_comp>` and reshape the reconstruction explicitly.
