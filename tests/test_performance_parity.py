"""Exact numerical and dispatch checks for the optimized execution paths."""
import importlib
import importlib.util
import unittest
from unittest.mock import patch

import numpy as np

from fABBA import ABBAbase, JABBA, QABBA, XABBA, fABBA, inverse_compress
from fABBA.jabba import inverset


class PerformanceParityTests(unittest.TestCase):
    def assert_exact(self, actual, expected):
        a, b = np.asarray(actual), np.asarray(expected)
        self.assertEqual(a.shape, b.shape)
        self.assertEqual(a.dtype, b.dtype)
        self.assertEqual(a.tobytes(), b.tobytes())

    def test_group_means_keep_observation_order(self):
        class AlternatingLabels:
            def fit_predict(self, x):
                return np.arange(len(x)) % 2

        model = ABBAbase(AlternatingLabels(), verbose=0)
        for dtype in (np.float32, np.float64):
            pieces = np.array([[1, 1e16], [3, -0.], [2, 1.], [3, 0.],
                               [2, -1e16], [4, -0.], [1, 1.], [5, 0.]], dtype=dtype)
            symbols, codebook = model.digitize(pieces)
            expected = np.array([pieces[::2].mean(axis=0), pieces[1::2].mean(axis=0)],
                                dtype=np.float64)
            self.assert_exact(codebook.centers, expected)
            self.assertEqual(''.join(symbols), 'AaAaAaAa')

    def test_raw_scale_and_fitted_pieces(self):
        x = np.array([0., 1., 0., 1., 0.])
        model = fABBA(tol=0, alpha=0, max_len=1, verbose=0).fit(x)
        self.assert_exact(model._std, np.array([0., 1.]))
        self.assert_exact(model.pieces_[:, 1], np.diff(x))
        self.assert_exact(model.pieces_[:, 2], np.zeros(4))

    def test_interpolation_respects_rounding_and_signed_zero(self):
        rng = np.random.default_rng(74)
        rows = np.column_stack((rng.integers(1, 48, 300), rng.normal(size=300)))
        rows[:3] = [[1, -0.], [49, 1.], [3, -1.]]
        start = -0.
        endpoint = start
        expected = [start]
        for length, increment in rows:
            expected.extend((endpoint + np.arange(1, int(length) + 1) * (increment / length)).tolist())
            endpoint += increment
        actual = inverse_compress(rows, start)
        self.assertIs(type(actual), list)
        self.assertTrue(all(type(value) is float for value in actual))
        self.assert_exact(actual, expected)

    def test_interpolation_respects_numpy_error_policy(self):
        with np.errstate(over='raise', under='raise'):
            with self.assertRaises(FloatingPointError):
                inverse_compress([[1, 1.5e308]], 1.5e308)
            with self.assertRaises(FloatingPointError):
                inverse_compress([[2, np.finfo(float).smallest_subnormal]], 0.)

    def test_decode_uses_first_matching_symbol_and_independent_rows(self):
        backends = [inverset]
        if importlib.util.find_spec('fABBA.jabba.inversetc'):
            backends.append(importlib.import_module('fABBA.jabba.inversetc'))
        for backend in backends:
            centers = np.array([[1., 1.], [3., -1.], [4., 3.]])
            alphabet = ['a', 'a', 'b']
            rows = np.asarray(backend.inv_digitize(['a', 'b', 'a'], centers, alphabet))
            self.assert_exact(rows, centers[[0, 2, 0]])
            rows[0, 0] = 9
            self.assertEqual(centers[0, 0], 1.)
            with self.assertRaisesRegex(ValueError, 'not in list'):
                backend.inv_digitize(['?'], centers, alphabet)
            with self.assertRaises(ValueError):
                backend.inv_digitize([], centers, alphabet)

    def test_rounded_euclidean_distance_tie(self):
        model = JABBA(tol=0.01, alpha=0.1, verbose=0)
        model.fit([[0., 1., 0.]], n_jobs=1)
        # The squared distances differ by one ulp, but their square roots tie.
        model.parameters.centers = np.array([[2., 2.**-26], [2., 0.]])
        model.parameters.alphabets = np.array(['A', 'B'])
        encoded, _ = model.transform([[0., 0.]], n_jobs=1)
        self.assertEqual(encoded, [['A']])
        self.assertIs(type(encoded[0][0]), np.str_)

    def test_list_alphabet_keeps_python_symbols(self):
        model = JABBA(tol=0.01, alpha=0.1, verbose=0)
        model.fit([[0., 1., 0.]], n_jobs=1)
        model.parameters.alphabets = ['x', 'y']
        pieces = np.array([[1., 1.], [1., -1.]])
        expected = [model.piece_to_symbol(piece) for piece in pieces]
        actual = model.transform_single_series(np.array([0., 1., 0.]))
        self.assertEqual(actual, expected)
        self.assertIs(type(actual[0]), str)

    def test_xabba_keeps_endpoint_tolerance(self):
        model = XABBA(tol=0.01, alpha=0.1, verbose=0)
        model.fit(np.array([[0., 1., 2., -1., 3.]]), n_jobs=1)
        symbols, _ = model.transform(np.array([[0., 1.05, 2.]]), n_jobs=1)
        self.assertEqual(len(symbols[0]), 1)

    def test_batched_transform_matches_scalar_dispatch(self):
        rng = np.random.default_rng(918)
        train = rng.normal(size=(4, 220))
        x = rng.normal(size=315)
        for cls in (JABBA, QABBA, XABBA):
            with self.subTest(cls=cls):
                model = cls(tol=0.01, alpha=0.01, verbose=0)
                model.fit(train, n_jobs=1)
                centers = model.parameters.centers.copy()
                module = importlib.import_module(cls.__module__)
                compress = module.compress_fp if cls == XABBA else module.compress
                pieces = np.asarray(compress(x, model.tol, model.max_len))[:, :2]
                self.assertGreater(len(pieces) * len(centers), 16384)
                expected = [model.piece_to_symbol(row) for row in pieces]
                actual = model.transform_single_series(x)
                self.assertEqual(actual, expected)
                self.assertIs(type(actual[0]), type(expected[0]))
                self.assert_exact(model.parameters.centers, centers)

    def test_quantization_is_local_to_one_series(self):
        rng = np.random.default_rng(2026)
        for cls in (QABBA, XABBA):
            model = cls(tol=0.01, alpha=0.1, verbose=0)
            model.fit(rng.normal(size=(3, 100)), n_jobs=1)
            q = model.quantizer_inc
            with patch.object(q, 'dequant', wraps=q.dequant) as dequant:
                model.transform(rng.normal(size=(2, 100)), n_jobs=1)
                self.assertEqual(dequant.call_count, 2)

    def test_subclass_can_override_symbol_mapping(self):
        class CustomJABBA(JABBA):
            def piece_to_symbol(self, piece):
                return 'custom'

        model = CustomJABBA(tol=0.01, alpha=0.1, verbose=0)
        x = np.array([[1., 2., 1.]])
        model.fit(x, n_jobs=1)
        self.assertEqual(model.transform(x, n_jobs=1)[0], [['custom', 'custom']])

    def test_joint_serial_and_parallel_fit(self):
        rng = np.random.default_rng(308)
        x = rng.normal(size=(4, 160))
        for cls in (JABBA, QABBA, XABBA):
            a = cls(tol=0.01, alpha=0.1, verbose=0)
            b = cls(tol=0.01, alpha=0.1, verbose=0)
            sa = a.fit_transform(x, n_jobs=1)
            sb = b.fit_transform(x, n_jobs=2)
            self.assertEqual(sa, sb)
            self.assert_exact(a.parameters.centers, b.parameters.centers)
            self.assert_exact(a.start_set, b.start_set)
            ya = a.inverse_transform(sa, n_jobs=1)
            yb = b.inverse_transform(sb, n_jobs=2)
            for row_a, row_b in zip(ya, yb):
                self.assert_exact(row_a, row_b)


if __name__ == '__main__':
    unittest.main()
