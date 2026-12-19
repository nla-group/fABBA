Installation, native extensions and platform support
====================================================

Install from PyPI
-----------------

fABBA requires Python 3.9 or later and NumPy >= 1.24, < 3.
Create a virtual environment and activate it for your shell.

.. code-block:: bash

   python -m venv .venv
   source .venv/bin/activate  # macOS or Linux

.. code-block:: powershell

   python -m venv .venv
   .\.venv\Scripts\Activate.ps1

Install the package in the active environment::

   python -m pip install --upgrade pip
   python -m pip install fABBA

When a matching wheel is available, pip installs the compiled extensions
without a local C compiler. To require binary packages for fABBA and all
dependencies, run ``python -m pip install --only-binary=:all: fABBA``.

Wheel compatibility
-------------------

The :doc:`release workflow <releasing>` targets standard 64-bit CPython
interpreters with the GIL enabled.

.. list-table:: Native wheel targets
   :header-rows: 1

   * - System
     - Architecture
     - CPython
   * - Linux with glibc 2.28 or later
     - x86_64, aarch64
     - 3.9–3.14
   * - macOS
     - Intel x86_64, Apple Silicon arm64
     - 3.9–3.14
   * - Windows
     - x64
     - 3.9–3.14
   * - Windows
     - ARM64
     - 3.12–3.14

macOS builds request a minimum deployment target of 11.0. Python and the
scientific dependencies may require a newer OS. On Apple Silicon, Python
running under Rosetta selects Intel wheels. Run ``python -m pip debug --verbose``
to inspect the wheel tags accepted by the current interpreter.

For platforms outside these targets, including Alpine Linux with musl, check
the availability of dependencies before building from source.

Check that native code is active
--------------------------------

This program performs a numerical roundtrip and displays the selected backend::

   import importlib
   import importlib.machinery
   import numpy as np
   from fABBA import fABBA

   implementation = importlib.import_module("fABBA.fabba")
   backend = importlib.import_module(implementation.compress.__module__)
   assert any(backend.__file__.endswith(suffix)
              for suffix in importlib.machinery.EXTENSION_SUFFIXES)
   x = np.sin(np.linspace(0, 6, 100))
   model = fABBA(tol=0, alpha=0, verbose=0)
   y = model.inverse_transform(model.fit_transform(x), start=x[0])
   np.testing.assert_allclose(y, x, atol=1e-12)
   print(backend.__file__)

Build from source
-----------------

Install the tools for your operating system.

* macOS: Xcode Command Line Tools (``xcode-select --install``).
* Windows: Visual Studio Build Tools with the **Desktop development with C++**
  workload and a Windows SDK, matching the Python architecture. MSVC is the
  compiler used by the release workflow.
* Debian/Ubuntu Linux: ``build-essential`` and the development headers for the
  selected Python (for system Python, typically ``python3-dev``).

Install from the repository root or build a published source distribution::

   python -m pip install --upgrade pip
   python -m pip install .
   # Alternatively, rebuild a published version from its sdist:
   python -m pip install --no-binary=fABBA --no-cache-dir fABBA

Build isolation installs setuptools, Cython and NumPy headers as specified in
``pyproject.toml``. For development, use ``python -m pip install -e .``.

Python-only installation
------------------------

To skip compilation of the fABBA extensions, install from the repository
root with the build variable ``FABBA_NO_EXTENSIONS`` set to ``1``.
NumPy, SciPy and other dependencies still need compatible distributions.

.. code-block:: bash

   FABBA_NO_EXTENSIONS=1 python -m pip install .

.. code-block:: powershell

   $env:FABBA_NO_EXTENSIONS = "1"
   try { python -m pip install . }
   finally { Remove-Item Env:FABBA_NO_EXTENSIONS }

The setting applies at build time. Changing it after installation leaves
the installed backend unchanged.

NumPy compatibility
-------------------

Native builds use NumPy 2.x headers and Cython 3.1.3 or later in the 3.x
series. The extensions use ``np.intp_t`` for index and label buffers in
Cython and ``dtype=np.intp`` for the corresponding NumPy arrays. This keeps
the buffer types consistent on 64-bit Windows, where C ``long`` is 32 bits.

See the `NumPy downstream compatibility guide <https://numpy.org/doc/stable/dev/depending_on_numpy.html>`_
for details on building extensions that support both NumPy 1.x and 2.x.
