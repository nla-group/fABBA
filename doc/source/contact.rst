Contact and support
===================

.. meta::
   :description: Report fABBA issues with a reproducible example, check the installed version or contact the authors about the research.

Bug reports and feature requests
--------------------------------

Use the `GitHub issue tracker <https://github.com/nla-group/fABBA/issues>`_ to report a bug or suggest a feature. For a numerical issue, include a small input, the estimator settings, the expected result and the actual output. For an exception, include the full traceback.

The following commands identify the operating system, Python version and installed packages. For installation problems, also include the installation command and the :doc:`backend check <installation>`.

.. code-block:: python

   import platform
   import sys
   import numpy as np
   import fABBA

   print(platform.platform())
   print(sys.version)
   print(np.__version__, fABBA.__version__)

Research questions
------------------

For questions about the methods, contact `Stefan Güttel <mailto:stefan.guettel@manchester.ac.uk>`_ or `Xinye Chen <mailto:xinye.chen@manchester.ac.uk>`_. The `repository references <https://github.com/nla-group/fABBA#references>`_ list the publications for each method.
