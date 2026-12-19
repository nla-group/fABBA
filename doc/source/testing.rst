Tests and documentation builds
==============================

.. meta::
   :description: Run the fABBA numerical tests, build the Sphinx documentation locally and verify examples against the Python and compiled implementations.

Run the tests
-------------

In a fresh virtual environment, install the test and documentation dependencies from the repository root. The editable installation uses the :doc:`source build requirements <installation>`.

.. code-block:: bash

   python -m pip install -e ".[test,docs]"
   python -m unittest discover -s tests -v
   python -m unittest discover -s tools -p "test_release.py" -v

``python runtest.py`` also runs the numerical suite. Pytest collects tests under ``tests/``. The tests in ``tools/`` check the release archive validator.

Build the documentation
-----------------------

Read the Docs uses ``doc/source/conf.py`` and treats Sphinx warnings as errors. Run both commands to check the generated pages and execute the examples marked for testing.

.. code-block:: bash

   python -m sphinx -W --keep-going -b html doc/source doc/_build/html
   python -m sphinx -W --keep-going -b doctest doc/source doc/_build/doctest

Open ``doc/_build/html/index.html`` to preview the site. The doctest report is in ``doc/_build/doctest/output.txt``. The :doc:`examples` page also includes complete scripts from ``example/`` that can be run separately.

Numerical accuracy
------------------

The numerical suite checks the per-segment error budget, the total polygonal error, endpoints, sample counts and reconstruction at zero tolerance. It compares ``max_len=1`` with exact first differences and tests a deterministic signal as both tolerances approach zero.

Other tests cover invalid inputs, missing values at the boundaries, constant features, custom alphabets, invalid symbols, codebook serialization and agreement between the estimator and functional APIs. Partition tests check that trailing samples are retained. Tests that depend on native modules run when the extensions are available.

Test a built wheel
------------------

Run ``python -m build`` to create distributions in ``dist/``. To compare the Python and compiled implementations, use the build options in :doc:`installation` and install each wheel in a separate environment. Run the tests outside the source directory so the imports resolve to the installed package.

For a native wheel, ``tools/check_wheel.py`` verifies that the installed package loads all 12 extensions and selects compiled compression. It runs the numerical tests and the four example programs. A skipped test fails this check. See :doc:`releasing` for the platform and NumPy compatibility matrix.
