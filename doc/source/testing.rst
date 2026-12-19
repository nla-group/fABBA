Testing, builds and numerical contracts
=======================================

Local checks
------------

From a fresh virtual environment in the repository root::

   python -m pip install -e ".[test,docs]"
   python -m unittest discover -s tests -v
   python -m unittest discover -s tools -p "test_release.py" -v
   python -m build
   python -m sphinx -W --keep-going -b html doc/source doc/_build/html
   python -m sphinx -W --keep-going -b doctest doc/source doc/_build/doctest

``python runtest.py`` runs the same numerical suite as
``python -m unittest discover -s tests``. Pytest also collects tests under
``tests/``. The tests under ``tools/`` check the release archive validator.

To compare the Python and compiled implementations, follow the build options
in :doc:`installation` and install each wheel in a separate environment.
Run tests outside the source directory so Python imports the installed
package.

Numerical accuracy
------------------

The suite tests per-segment squared-error budgets and the total polygonal error
bound, preservation of endpoints and sample count, and reconstruction in the
zero-tolerance limit. ``max_len=1`` is checked against exact first differences.
The full symbolic pipeline is tested as both tolerances approach zero on a
fixed deterministic signal. Tests do **not** assert universal monotone RMSE,
cluster counts or a particular symbol string.

Other regression contracts include malformed inputs, NaN boundary handling,
non-mutation, zero-variance grouping, custom alphabets, decoding errors,
functional/estimator equivalence, JSON/pickle roundtrips, partition remainders
in fABBA and JABBA, and avoiding plotting initialization during package import.
Tests that require native modules run only when extensions are installed.

Native wheels
-------------

``tools/check_wheel.py`` checks that the installed package loads all 12
extensions and uses the compiled backend. It runs the numerical tests and
the four programs in :doc:`examples`. A skipped test fails this check.
See :doc:`releasing` for platform and NumPy compatibility checks.
