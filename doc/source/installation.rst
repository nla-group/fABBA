Installation
============

.. meta::
   :description: Install fABBA with pip or conda, check the Python or Cython backend and build from source on Linux, macOS or Windows.

fABBA requires Python 3.9 or later and NumPy ``>=1.24,<3``. A matching wheel includes the compiled extensions, so pip can install it without a local C compiler. A source build can also use the Python implementation.

Install from PyPI
-----------------

Create a virtual environment and activate it. On macOS or Linux, use the following commands in a terminal.

.. code-block:: bash

   python -m venv .venv
   source .venv/bin/activate

On Windows, use PowerShell.

.. code-block:: powershell

   python -m venv .venv
   .\.venv\Scripts\Activate.ps1

Install the package in the active environment.

.. code-block:: bash

   python -m pip install --upgrade pip
   python -m pip install fABBA

To require wheels for fABBA and all dependencies, use ``python -m pip install --only-binary=:all: fABBA``. If pip cannot find a compatible distribution, check the interpreter and platform against the wheel targets below.

Install with conda
------------------

The `conda-forge package <https://anaconda.org/conda-forge/fabba>`_ is available as ``fabba``. In an active conda environment, run the following command.

.. code-block:: bash

   conda install -c conda-forge fabba

Check the installation
----------------------

Run this check from outside the repository so that Python imports the installed copy. It prints the package version, its location and the compression module, then checks the reconstruction of a short signal.

.. code-block:: python

   import importlib
   import numpy as np
   import fABBA

   implementation = importlib.import_module("fABBA.fabba")
   print(fABBA.__version__, fABBA.__file__)
   print(implementation.compress.__module__)

   x = np.array([5., 6., 7., 6., 5.])
   model = fABBA.fABBA(tol=0, alpha=0, verbose=0)
   y = model.inverse_transform(model.fit_transform(x), start=model.start_)
   np.testing.assert_allclose(y, x, atol=1e-12)

A module name beginning with ``fABBA.extmod.`` indicates compiled compression. The module ``fABBA.chainApproximation`` provides the Python implementation. Both support the :doc:`quickstart`.

If Python cannot import the package, use ``python -m pip show fABBA`` and ``python -c "import sys; print(sys.executable)"`` to check which environment is active. In a notebook, compare the kernel's ``sys.executable`` with that path.

Wheel compatibility
-------------------

The :doc:`release workflow <releasing>` targets standard 64-bit CPython interpreters with the GIL enabled. Check the `files for the desired release <https://pypi.org/project/fABBA/#files>`_ to see which builds are available.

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

macOS builds request a minimum deployment target of 11.0. Python and the scientific dependencies may require a newer OS. On Apple Silicon, Python running under Rosetta selects Intel wheels. Run ``python -m pip debug --verbose`` to inspect the wheel tags accepted by the current interpreter.

For platforms outside these targets, including Alpine Linux with musl, check for compatible dependencies before building from source.

Build from source
-----------------

A native build requires a compiler and Python development headers for the selected interpreter.

* On macOS, install the Xcode Command Line Tools with ``xcode-select --install``.
* On Windows, install Visual Studio Build Tools with the **Desktop development with C++** workload and a Windows SDK matching the Python architecture.
* On Debian or Ubuntu, install ``build-essential`` and the development headers for the selected Python, typically ``python3-dev`` for system Python.

To install the current repository version, clone the source and run pip in the project directory.

.. code-block:: bash

   git clone https://github.com/nla-group/fABBA.git
   cd fABBA
   python -m pip install .

Build isolation installs setuptools, Cython and NumPy headers as specified in ``pyproject.toml``. For an editable installation, use ``python -m pip install -e .``. To build a published source distribution instead, use ``python -m pip install --no-binary=fABBA --no-cache-dir fABBA``.

Python-only installation
------------------------

To skip compilation of the fABBA extensions, set ``FABBA_NO_EXTENSIONS=1`` when installing from the repository root. NumPy, SciPy and other dependencies still need compatible distributions.

On macOS or Linux, set the variable for the installation command.

.. code-block:: bash

   FABBA_NO_EXTENSIONS=1 python -m pip install .

In Windows PowerShell, set the variable for the build and remove it afterwards.

.. code-block:: powershell

   $env:FABBA_NO_EXTENSIONS = "1"
   try { python -m pip install . }
   finally { Remove-Item Env:FABBA_NO_EXTENSIONS }

The setting applies at build time. Changing it after installation leaves the installed backend unchanged. A Python-only installation can emit warnings about missing Cython extensions when imported.

NumPy compatibility
-------------------

Native builds use NumPy 2.x headers and Cython 3.1.3 or later in the 3.x series. The extensions use ``np.intp_t`` for index and label buffers in Cython and ``dtype=np.intp`` for the corresponding NumPy arrays. This keeps the buffer types consistent on 64-bit Windows, where C ``long`` is 32 bits.

See the `NumPy downstream compatibility guide <https://numpy.org/doc/stable/dev/depending_on_numpy.html>`_ for details on building extensions that support both NumPy 1.x and 2.x.
