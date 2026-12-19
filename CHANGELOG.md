# Changelog

## 1.5.4 (unreleased)

- Use NumPy's pointer-sized integer type for indices and labels in Cython
  aggregation routines. This fixes buffer type mismatches on 64-bit Windows
  when the integer widths of NumPy and C differ.
- Share the aggregation implementation across platforms while keeping the
  existing Windows extension names available.
- Add regression tests for intermittent series in JABBA and for the types
  and shapes of arrays returned by the native extensions.
- Exclude generated C files and compiled objects from source distributions.
  The distribution includes the Cython sources, tests and examples.

## 1.5.3

- Improve validation of time series, tolerances and custom alphabets.
- Preserve partition boundaries and trailing samples in fABBA and JABBA.
- Support JSON codebook export and import with `Model.to_dict()` and
  `Model.from_dict()`.
