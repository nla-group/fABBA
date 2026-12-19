# fABBA

[![Tests](https://github.com/nla-group/fABBA/actions/workflows/tests.yml/badge.svg)](https://github.com/nla-group/fABBA/actions/workflows/tests.yml) [![PyPI](https://img.shields.io/pypi/v/fABBA?color=2563eb)](https://pypi.org/project/fABBA/) [![Download Status](https://static.pepy.tech/badge/fABBA)](https://pypi.org/project/fABBA/) [![Documentation](https://readthedocs.org/projects/fabba/badge/?version=latest)](https://fabba.readthedocs.io/) [![License: BSD-3-Clause](https://img.shields.io/badge/license-BSD--3--Clause-059669)](https://github.com/nla-group/fABBA/blob/master/LICENSE) [![DOI](https://joss.theoj.org/papers/10.21105/joss.06294/status.svg)](https://doi.org/10.21105/joss.06294)

**fABBA is a Python library that converts time series into strings of symbols.** It fits straight lines to a signal and groups segments with similar durations and changes in value. Each group gets a character and an entry in a **codebook**. You can search the string for repeated patterns, count symbols to build features or use the codebook to reconstruct the signal approximately.

[Documentation](https://fabba.readthedocs.io/en/latest/) · [Quickstart](https://fabba.readthedocs.io/en/latest/quickstart.html) · [Examples](https://fabba.readthedocs.io/en/latest/examples.html) · [API reference](https://fabba.readthedocs.io/en/latest/api_reference.html) · [Issues](https://github.com/nla-group/fABBA/issues)

## Installation

fABBA requires Python 3.9 or later and NumPy 1.24 or later in the 1.x or 2.x series. Install from PyPI in a virtual environment.

```bash
python -m pip install fABBA
```

For [conda-forge](https://anaconda.org/conda-forge/fabba), run `conda install -c conda-forge fabba`. The [installation guide](https://fabba.readthedocs.io/en/latest/installation.html) covers native wheels, source builds and Python-only installation with `FABBA_NO_EXTENSIONS=1`.

## Encode a repeated pattern

The signal below rises from 5 to 7 and falls back to 5 twice. Two intermediate samples differ slightly between cycles.

```python
import numpy as np
from fABBA import fABBA

x = np.array([5, 6.1, 7, 6, 5, 6, 7, 5.9, 5])
model = fABBA(tol=0.02, alpha=0.1, sorting="lexi", verbose=0)
symbols = model.fit_transform(x)
decoded = model.inverse_transform(symbols, start=model.start_)

print(symbols)
model.print_parameters()
print(decoded)
```

```text
aAaA
A: length=2, increment=-2
a: length=2, increment=2
[5.0, 6.0, 7.0, 6.0, 5.0, 6.0, 7.0, 6.0, 5.0]
```

In this codebook, `a` rises by 2 over two sample intervals and `A` falls by 2 over the same duration. The four symbols span eight intervals, giving nine samples when you include the starting value of 5.

The approximation is **lossy**. Both 6.1 and 5.9 reconstruct as 6.0. To decode later, [save the codebook](https://fabba.readthedocs.io/en/latest/serialization.html) with the symbols and starting value. A new fit can give the same character a different meaning.

## Choose an estimator

| Goal | Estimator | Main setting |
| --- | --- | --- |
| Learn an alphabet from one series | [`fABBA`](https://fabba.readthedocs.io/en/latest/parameters.html) | `alpha` sets the grouping radius. |
| Request a number of clusters | [`ABBA`](https://fabba.readthedocs.io/en/latest/extension.html#k-means) | `k` sets the number of k-means clusters. |
| Supply a clustering algorithm | [`ABBAbase`](https://fabba.readthedocs.io/en/latest/extension.html#custom-clustering) | `clustering` must implement `fit_predict`. |
| Compare series or encode new observations | [`JABBA`](https://fabba.readthedocs.io/en/latest/multivariate.html) | Fit one codebook and reuse it with `transform`. |
| Study the effect of codebook precision | [`QABBA` and `XABBA`](https://fabba.readthedocs.io/en/latest/extension.html#quantized-codebooks) | `bits_for_len` and `bits_for_inc` set the two bit widths. |

Both quantized models store a duration. For the second coordinate, `QABBA` stores the change in value and `XABBA` stores the value at the end of the segment.

## Balance detail and alphabet size

The [sine wave example](https://fabba.readthedocs.io/en/latest/quickstart.html#try-a-longer-signal) represents 1,000 samples with 17 segments and five distinct symbols. The reconstructed wave follows the cycles but misses the tops of the peaks.

![A sine wave in blue and its piecewise linear reconstruction in orange](https://raw.githubusercontent.com/nla-group/fABBA/master/figs/demo.png)

- Lower `tol` to follow finer changes in the signal. This usually produces more segments and a longer string.
- Lower `alpha` to distinguish more segment shapes. This usually increases the number of distinct symbols.
- Compare the reconstructed signal with the input. The segment tolerance alone cannot predict the final root mean squared error (RMSE).

The [step-by-step pipeline](https://fabba.readthedocs.io/en/latest/main_comp.html) compares the error before and after grouping the segments. The [parameter guide](https://fabba.readthedocs.io/en/latest/parameters.html) explains how to choose tolerances for different signal scales.

## Share a codebook across series

The bundled Beef dataset contains 30 training series and 30 test series, each with 470 samples. Fit `JABBA` on the training rows, then encode the test rows with the same symbol meanings.

```python
from fABBA import JABBA, loadData

train, test = loadData("Beef")
model = JABBA(tol=0.0005, alpha=0.1, verbose=0)
train_symbols = model.fit_transform(train, n_jobs=1)
test_symbols, starts = model.transform(test, n_jobs=1)
decoded_test = model.inverse_transform(test_symbols, start_set=starts, n_jobs=1)
print(len(test_symbols), len(starts), len(decoded_test))
```

Each test series has its own starting value. A codebook entry can span a different number of intervals from the piece it replaces, so check decoded lengths before computing pointwise errors. The [JABBA guide](https://fabba.readthedocs.io/en/latest/multivariate.html) also covers multichannel data and feature extraction.

## Examples and experiments

The [example programs](https://github.com/nla-group/fABBA/tree/master/example) generate their inputs locally. After installing fABBA, run them from the repository root.

| Command | What it shows |
| --- | --- |
| `python example/toy_models.py` | How noise, steps and trends affect symbol counts |
| `python example/tolerance_sweep.py` | Polygonal and symbolic reconstruction errors |
| `python example/export_codebook.py` | How to decode a JSON export without fitting again |
| `python example/shared_codebook.py` | How to classify signals using symbol frequencies |

The [examples guide](https://fabba.readthedocs.io/en/latest/examples.html) includes sample results, datasets and instructions for reproducing the [research experiments](https://github.com/nla-group/fABBA/tree/master/exp). See also the [image example](https://fabba.readthedocs.io/en/latest/extension.html#image-helpers) and the [C++ implementation](https://github.com/nla-group/cabba).

## References

Cite the software and the method used in your work. BibTeX entries for all five references are available in [CITATION.bib](https://github.com/nla-group/fABBA/blob/master/CITATION.bib).

1. **fABBA software** — Chen, X. & Güttel, S. (2024). [fABBA: A Python library for the fast symbolic approximation of time series](https://doi.org/10.21105/joss.06294). *Journal of Open Source Software*, 9(95), 6294.
2. **fABBA method** — Chen, X. & Güttel, S. (2023). [An efficient aggregation method for the symbolic representation of temporal data](https://doi.org/10.1145/3532622). *ACM Transactions on Knowledge Discovery from Data*, 17(1), 1–22.
3. **JABBA** — Chen, X. (2024). [Parallel Two-Stage Approach for Joint Symbolic Approximation of Time Series](https://arxiv.org/abs/2401.00109).
4. **QABBA** — Carson, E., Chen, X., He, F., & Kang, C. (2026). [QABBA: Symbolic Time-Series Compression via Integer-Quantized Aggregation](https://arxiv.org/abs/2411.15209v4). arXiv:2411.15209v4.
5. **XABBA / LLM-ABBA** — Chen, X., Carson, E., & Kang, C. (2026). [LLM-ABBA: Understanding Time Series via Symbolic Approximation](https://doi.org/10.1109/TSP.2026.3662011). *IEEE Transactions on Signal Processing*, 74, 1218–1232. [Preprint](https://arxiv.org/abs/2411.18506).

## License

fABBA is distributed under the [BSD 3-Clause License](https://github.com/nla-group/fABBA/blob/master/LICENSE).
