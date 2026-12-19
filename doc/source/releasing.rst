Build and publish a PyPI release
================================

The `Release wheels workflow <https://github.com/nla-group/fABBA/actions/workflows/wheels.yml>`_
produces one source distribution and 33 native wheels. Publication is a
separate step performed by a PyPI project maintainer.

Prepare a release
-----------------

1. Set the version in ``fABBA/__init__.py`` and update ``CHANGELOG.md``.
   Check the `PyPI release history <https://pypi.org/project/fABBA/#history>`_
   before choosing the version. PyPI cannot reuse a distribution filename.
2. Push the reviewed commit to GitHub. In **Actions**, select **Release
   wheels**, choose **Run workflow**, then select the release branch.
   Pushing a tag matching ``v*`` also starts the workflow.
3. Check the commit ID on the workflow run and wait for the source, wheel,
   NumPy compatibility and candidate jobs to pass.

Build and test coverage
-----------------------

Each platform builds from the same source archive. The six build targets
cover the operating systems, processor architectures and Python versions
listed in :doc:`installation`. Linux wheels use manylinux 2.28.

Each wheel runs the native module checks, numerical tests and examples
described in :doc:`testing`. Separate jobs install the wheels with NumPy 1.24
on Python 3.9 and NumPy 1.26 on Python 3.12 on Linux x86_64, Windows x64 and
macOS arm64.

The candidate job checks project names, versions, wheel tags, platform
coverage and extension counts. It also runs Twine's metadata checks.
Download the **pypi-release-candidate** artifact from the successful run
and extract it into a new, empty ``release-candidate`` directory.

Validate the downloaded files
-----------------------------

From the repository root at the same commit, run the following commands
in a virtual environment.

.. code-block:: console

   $ python -m pip install --upgrade twine packaging
   $ python tools/check_release.py release-candidate
   $ python -m twine check --strict "release-candidate/*"

Confirm that the reported version matches the intended release and that
the directory contains exactly one ``.tar.gz`` file and 33 ``.whl`` files.
If a check fails, correct the source or build configuration and generate
a new candidate.

Publish and verify
------------------

Create a `PyPI API token <https://pypi.org/manage/account/token/>`_ scoped
to the fABBA project. After reviewing the candidate, upload the complete
set of checked files. Enter the token at the password prompt.

.. code-block:: console

   $ python -m twine upload --username __token__ "release-candidate/*"

Keep the token out of source files, command history and build logs.
Check the published file list on PyPI. In a fresh environment, replace
``VERSION`` with the published version and install from a wheel.

.. code-block:: console

   $ python -m pip install --only-binary=:all: "fABBA==VERSION"

Run the backend check in :doc:`installation` on each supported platform.
For additional release targets, update the workflow matrix, the cibuildwheel
selectors in ``pyproject.toml`` and the coverage checks in
``tools/check_release.py`` together.
