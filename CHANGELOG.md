# Changelog

## 1.5.5

### Performance

- Speed up fABBA compression and reconstruction by reusing segment slopes and allocating the reconstruction buffer once in the compiled backend.
- Compute codebook means for fABBA, ABBA and ABBAbase in stable groups to preserve the original order of floating-point operations.
- Match segments to codebook entries in bounded batches in JABBA, QABBA and XABBA. QABBA and XABBA now dequantize the codebook once per series.
- Reduce copying during decoding and skip thread pool creation for single-worker compression.

### Fixes and compatibility

- Fix NumPy buffer type mismatches on 64-bit Windows by using pointer-sized indices and labels in Cython aggregation routines. The existing Windows extension names remain available.
- Initialize segment state and sorting buffers in the native extensions. Direct calls to the compression kernels now return zeros for previously uninitialized fields when the input has fewer than two samples.
- Include the Cython sources, tests and examples in the source distribution and exclude generated C files and compiled objects.
- Add regression tests for intermittent series, native array types, rounding, tie handling and serial and parallel execution.

### Documentation

- Expand the installation, modeling and reconstruction guides and add examples of shared codebooks and JSON export.
- Update the QABBA and LLM-ABBA references and provide BibTeX entries for all five papers listed in the README.

## 1.5.3

- Improve validation of time series, tolerances and custom alphabets.
- Preserve partition boundaries and trailing samples in fABBA and JABBA.
- Support JSON codebook export and import with `Model.to_dict()` and `Model.from_dict()`.
