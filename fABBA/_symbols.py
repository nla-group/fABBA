"""Shared operations on two-coordinate codebooks."""
import numpy as np


def group_centers(pieces, labels, n_groups):
    """Compute means in original row order, keeping the label-to-center mapping."""
    # Preserve NumPy's reduction order and dtype, including for float32 inputs.
    centers = np.empty((n_groups, 2), dtype=np.result_type(pieces.dtype, np.float64))
    if not isinstance(labels, np.ndarray) or labels.ndim != 1 or labels.dtype.kind not in "iu":
        # Custom estimators may supply other label types.
        for group in range(n_groups):
            centers[group] = np.mean(pieces[np.argwhere(labels == group), :], axis=0)
        return centers

    order = np.argsort(labels, kind="stable")
    bounds = np.searchsorted(labels[order], np.arange(n_groups + 1))
    grouped = pieces[order, :].reshape(-1, 1, 2)
    for group, (first, last) in enumerate(zip(bounds, bounds[1:])):
        centers[group] = np.mean(grouped[first:last], axis=0)
    return centers


def lookup_centers(symbols, centers, alphabet):
    """Gather independent center rows for the legacy and joint decoders."""
    if (isinstance(symbols, (str, list)) and len(symbols)
            and isinstance(centers, np.ndarray) and centers.ndim == 2
            and isinstance(alphabet, list)):
        lookup = {}
        try:
            for i, symbol in enumerate(alphabet):
                lookup.setdefault(symbol, i)  # list.index selects the first occurrence.
            indices = [lookup[symbol] for symbol in symbols]
        except (KeyError, TypeError):
            pass
        else:
            return centers[indices, :2]
    # Keep list.index errors, unhashable symbols and empty-input behavior.
    return np.vstack([centers[alphabet.index(symbol)][:2] for symbol in symbols])


def nearest_symbols(pieces, centers, alphabet):
    """Match pairs in bounded blocks, retaining the first minimum and symbol dtype."""
    # A user-supplied codebook or alphabet can require scalar indexing.
    if (not isinstance(centers, np.ndarray) or centers.ndim != 2
            or centers.shape[1] != 2 or len(centers) == 0
            or centers.dtype.kind != "f" or not isinstance(alphabet, np.ndarray)):
        return [alphabet[np.argmin(np.linalg.norm(centers - piece, ord=2, axis=1))]
                for piece in pieces]

    # Two float64 buffers of about 128 KiB each, or one row for a larger codebook.
    block_size = max(1, 16384 // len(centers))
    symbols = []
    for start in range(0, len(pieces), block_size):
        block = pieces[start:start + block_size]
        d0 = centers[None, :, 0] - block[:, None, 0]
        d1 = centers[None, :, 1] - block[:, None, 1]
        d0 *= d0
        d1 *= d1
        d0 += d1
        # Distinct squared distances can become equal after rounding the norm.
        np.sqrt(d0, out=d0)
        symbols.extend(alphabet[d0.argmin(axis=1)])
    return symbols
