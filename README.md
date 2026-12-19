# fABBA

[![Tests](https://github.com/nla-group/fABBA/actions/workflows/tests.yml/badge.svg)](https://github.com/nla-group/fABBA/actions/workflows/tests.yml)
[![PyPI](https://img.shields.io/pypi/v/fABBA?color=2563eb)](https://pypi.org/project/fABBA/)
[![Download Status](https://static.pepy.tech/badge/fABBA)](https://pypi.org/project/fABBA/)
[![Documentation](https://readthedocs.org/projects/fabba/badge/?version=latest)](https://fabba.readthedocs.io/)
[![License: BSD-3-Clause](https://img.shields.io/badge/license-BSD--3--Clause-059669)](https://github.com/nla-group/fABBA/blob/master/LICENSE)
[![DOI](https://joss.theoj.org/papers/10.21105/joss.06294/status.svg)](https://doi.org/10.21105/joss.06294)

fABBA turns a time series into a string of symbols. It fits a polygonal
chain to the data, then groups segments with similar durations and changes
in value. Each group gets a symbol. The string, the codebook and the first
sample let you reconstruct an approximation of the original signal.

- Use **fABBA** for a single series when you want the data and a tolerance to
  determine the alphabet size. It sorts the segments to speed up grouping.
- Use **ABBA** for k-means clustering with a chosen number of groups.
- Use **JABBA** for a shared codebook across series or channels. This gives
  symbols the same meaning across training and test examples.

[Quickstart](https://fabba.readthedocs.io/en/latest/quickstart.html) ·
[Examples](https://fabba.readthedocs.io/en/latest/examples.html) ·
[Parameters](https://fabba.readthedocs.io/en/latest/parameters.html) ·
[Saving a codebook](https://fabba.readthedocs.io/en/latest/serialization.html)

## Installation

Use Python 3.9 or later with NumPy 1.24 or later in the 1.x or 2.x series.
Install from PyPI in a virtual environment on Windows, macOS or Linux.

```bash
python -m pip install fABBA
```

The package is also available from [conda-forge](https://anaconda.org/conda-forge/fabba).

```bash
conda install -c conda-forge fabba
```

If pip cannot find a compatible wheel, building the native extensions requires
a C compiler. For a Python-only build, set `FABBA_NO_EXTENSIONS=1` before
installing from source. See the [installation guide](https://fabba.readthedocs.io/en/latest/installation.html)
for platform requirements and instructions for checking the active backend.

To install from the repository, run

```bash
git clone https://github.com/nla-group/fABBA.git
cd fABBA
python -m pip install .
```

## Encode and reconstruct a signal

This example uses a sine wave with a nonzero starting value. Recurring groups
of symbols reflect the repeated shape of the wave.

```python
import numpy as np
from fABBA import fABBA

x = 5 + np.sin(0.05 * np.arange(1000))
model = fABBA(tol=0.1, alpha=0.1, sorting="2-norm", verbose=0)
symbols = model.fit_transform(x)
decoded = np.asarray(model.inverse_transform(symbols, start=model.start_))

print(symbols)
print("Samples per symbol:", len(x) / len(symbols))
print("RMSE:", np.sqrt(np.mean((x - decoded) ** 2)))
```

![A sine wave and its symbolic reconstruction](https://raw.githubusercontent.com/nla-group/fABBA/master/figs/demo.png)

`tol` controls the error allowed when fitting individual segments. Lower
values usually produce more segments and a longer string. `alpha` controls
the grouping radius. Lower values usually give a larger alphabet. Both
steps can introduce error, so measure the final reconstruction error on
your data.

Each row in `model.parameters.centers` gives the mean duration and increment
for the corresponding entry in `model.parameters.alphabets`. To decode later,
save `model.parameters.to_dict()`, the symbol string and `model.start_`.
Fitting a second model can change the meaning of a symbol.

## Work with the segments directly

The functional API exposes the two stages separately. Compare `polygon`
with `decoded` to see how grouping the segments affects the reconstruction.

```python
import numpy as np
from fABBA import compress, digitize, inverse_compress, inverse_digitize, quantize

x = np.sin(0.05 * np.arange(1000))
pieces = compress(x, tol=0.1)
polygon = inverse_compress(pieces, x[0])
symbols, codebook = digitize(pieces, alpha=0.1, sorting="2-norm", scl=1)
decoded = inverse_compress(quantize(inverse_digitize(symbols, codebook)), x[0])
```

## Choose the number of clusters

Use `ABBA` to specify `k` directly. For a custom clustering estimator with
a `fit_predict` method, pass it to `ABBAbase`.

```python
import numpy as np
from sklearn.cluster import KMeans
from fABBA import ABBA, ABBAbase

x = np.sin(0.05 * np.arange(1000))
abba = ABBA(tol=0.1, k=5, verbose=0)
symbols = abba.fit_transform(x)
decoded = abba.inverse_transform(symbols, start=x[0])

clustering = KMeans(n_clusters=5, n_init=10, random_state=0)
custom = ABBAbase(tol=0.1, clustering=clustering, verbose=0)
custom_symbols = custom.fit_transform(x)
```

## Share a codebook with JABBA

The bundled Beef dataset has one series per row. Fit on the training set
and encode the test set with the same codebook. Pass the starting values
returned by `transform` when decoding the test series.

```python
from fABBA import JABBA, loadData

train, test = loadData("Beef")
joint = JABBA(tol=0.0005, init="agg", alpha=0.1, verbose=0)
train_symbols = joint.fit_transform(train, n_jobs=1)
test_symbols, starts = joint.transform(test, n_jobs=1)
decoded_test = joint.inverse_transform(test_symbols, start_set=starts, n_jobs=1)
```

For multichannel data such as `loadData("BasicMotions")`, each split
contains multiple observations. Select one observation with `train[0]`
to process its channels together. See the
[JABBA guide](https://fabba.readthedocs.io/en/latest/multivariate.html)
for input shapes and reconstruction lengths.

## Quantized and fixed-point representations

`QABBA` and `XABBA` let you specify the precision of segment durations and
increments. This example uses 8 bits for durations and 16 bits for increments.

```python
from fABBA import QABBA, XABBA, loadData

train, test = loadData("Beef")
for method in (QABBA, XABBA):
    model = method(tol=0.0005, init="agg", alpha=0.1, verbose=0,
                   bits_for_len=8, bits_for_inc=16)
    train_symbols = model.fit_transform(train, n_jobs=1)
    test_symbols, starts = model.transform(test, n_jobs=1)
    decoded_test = model.inverse_transform(test_symbols, start_set=starts, n_jobs=1)
```

## Approximate an image

Run this example from the repository root to use the images in `samples/img`.
The image helpers flatten the pixels into a signal and store the shape and
normalization on the fitted model. Decoding returns an 8-bit image.

```python
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from fABBA import fABBA, image_compress, image_decompress
from fABBA.load_datasets import load_images

image = np.asarray(Image.fromarray(load_images()[0]).resize((100, 100)))
model = fABBA(tol=0.1, alpha=0.01, sorting="2-norm", verbose=0)
symbols = image_compress(model, image)
decoded = image_decompress(model, symbols)

fig, axes = plt.subplots(1, 2)
axes[0].imshow(image)
axes[1].imshow(decoded)
plt.show()
```

![Original image](https://raw.githubusercontent.com/nla-group/fABBA/master/figs/img.png)
![Reconstructed image](https://raw.githubusercontent.com/nla-group/fABBA/master/figs/inverse_img.png)

## Examples and research datasets

Run the following examples from the repository root. Each generates its
own input data and prints numerical results.

```bash
python example/toy_models.py
python example/export_codebook.py
python example/tolerance_sweep.py
python example/shared_codebook.py
```

Additional time series are available from the [UCI Machine Learning Repository](https://archive.ics.uci.edu/datasets)
and the [UCR and UEA archives](https://www.timeseriesclassification.com/).

The [experiments](https://github.com/nla-group/fABBA/tree/master/exp) for
*An efficient aggregation method for the symbolic representation of temporal data*
use a separate historical environment with `numpy>=1.19,<1.20`. Some scripts
also require the [UCR Archive 2018](https://www.cs.ucr.edu/~eamonn/time_series_data_2018/),
Matplotlib, scikit-learn, pandas, tqdm and tslearn. Build the experimental
Cython modules in that environment.

```bash
cd exp/src
python setup.py build_ext --inplace
```

For the C++ implementation, see [cabba](https://github.com/nla-group/cabba).

## References

Cite the software and the method used in your work. See also
[CITATION.bib](https://github.com/nla-group/fABBA/blob/master/CITATION.bib).

1. **fABBA software** — Chen, X. & Güttel, S. (2024).
   [fABBA: A Python library for the fast symbolic approximation of time series](https://doi.org/10.21105/joss.06294).
   *Journal of Open Source Software*, 9(95), 6294.
2. **fABBA method** — Chen, X. & Güttel, S. (2023).
   [An efficient aggregation method for the symbolic representation of temporal data](https://doi.org/10.1145/3532622).
   *ACM Transactions on Knowledge Discovery from Data*, 17(1), 22.
3. **JABBA** — Chen, X. (2024).
   [Parallel Two-Stage Approach for Joint Symbolic Approximation of Time Series](https://arxiv.org/abs/2401.00109).
4. **QABBA** — Carson, E., Chen, X., & Kang, C. (2025).
   [Quantized symbolic time series approximation](https://arxiv.org/abs/2411.15209).
5. **XABBA / LLM-ABBA** — Carson, E., Chen, X., & Kang, C. (2024).
   [LLM-ABBA: Understanding time series via symbolic approximation](https://arxiv.org/abs/2411.18506).

## License

fABBA is distributed under the [BSD 3-Clause License](https://github.com/nla-group/fABBA/blob/master/LICENSE).
