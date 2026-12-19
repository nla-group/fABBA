Release builds and verification
===============================

.. meta::
   :description: See how fABBA source distributions and wheels are built, tested against NumPy versions and checked before publication on PyPI.

The `Release wheels workflow <https://github.com/nla-group/fABBA/actions/workflows/wheels.yml>`_ builds one source distribution and 33 native wheels. All six platform targets use the same source archive. The :doc:`installation` guide lists the operating systems, architectures and Python versions.

Version and source
------------------

The package version comes from ``fABBA/__init__.py``. The `change log <https://github.com/nla-group/fABBA/blob/master/CHANGELOG.md>`_ describes the changes for each version. The `PyPI release history <https://pypi.org/project/fABBA/#history>`_ lists published releases.

A Git tag matching ``v*`` or a manual run of **Release wheels** starts the build. The workflow also tests pull requests affecting the package, tests or build configuration. Each run identifies the source commit.

Build and test coverage
-----------------------

Every wheel passes through the native module checks, numerical tests and example programs described in :doc:`testing`. Separate jobs test NumPy 1.24 on Python 3.9 and NumPy 1.26 on Python 3.12 for Linux x86_64, Windows x64 and macOS arm64.

The final job checks project names, versions, wheel tags, platform coverage and extension counts. It runs Twine's metadata checks and collects the distributions in the **pypi-release-candidate** artifact. PyPI publication is a separate step.

Validate a release archive
--------------------------

Extract the artifact into an empty ``release-candidate`` directory at the repository root. Use the same source commit as the workflow run and execute the checks in a virtual environment.

.. code-block:: bash

   python -m pip install --upgrade twine packaging
   python tools/check_release.py release-candidate
   python -m twine check --strict "release-candidate/*"

The version should match the release, and the directory should contain one ``.tar.gz`` file and 33 ``.whl`` files. The workflow matrix, the cibuildwheel selectors in ``pyproject.toml`` and the coverage checks in ``tools/check_release.py`` define the expected set of wheels.

Publication on PyPI
-------------------

A PyPI project maintainer can upload the verified distributions with Twine. Use a `PyPI API token <https://pypi.org/manage/account/token/>`_ scoped to fABBA and enter it at the password prompt.

.. code-block:: bash

   python -m twine upload --username __token__ "release-candidate/*"

To verify an installation from PyPI, compare the published files with the checked archive. In a new environment, replace ``VERSION`` with the release number, install a wheel and run the backend check in :doc:`installation`.

.. code-block:: bash

   python -m pip install --only-binary=:all: "fABBA==VERSION"
