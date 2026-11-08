"""Exact longest common subsequence and the containment measures built on it."""

from __future__ import annotations

if __package__ in (None, ""):  # pragma: no cover
    import sys as _sys, pathlib as _pl
    _sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))

from collections import Counter
from difflib import SequenceMatcher
from typing import Callable, Hashable, Sequence

import numpy as np

try:
    from numba import njit
    HAVE_NUMBA = True
except ImportError:  # pragma: no cover
    HAVE_NUMBA = False

    def njit(fn):
        return fn

__all__ = [
    "lcs_length", "ratcliff_length", "containment", "multiset_containment",
    "multiset_overlap", "Encoder", "batch_lcs", "flatten", "HAVE_NUMBA",
]


def ratcliff_length(a: Sequence[Hashable], b: Sequence[Hashable]) -> int:
    """The submitted paper's measure: summed difflib matching blocks."""
    return sum(bl.size for bl in SequenceMatcher(a=list(a), b=list(b), autojunk=False)
               .get_matching_blocks())


def _lcs_bitparallel(a: Sequence[Hashable], b: Sequence[Hashable]) -> int:
    masks: dict[Hashable, int] = {}
    for i, tok in enumerate(a):
        masks[tok] = masks.get(tok, 0) | (1 << i)
    full = (1 << len(a)) - 1
    v = full
    for tok in b:
        m = masks.get(tok, 0)
        u = v & m
        v = ((v + u) | (v - u)) & full
    return bin(full & ~v).count("1")


def _lcs_predicate(a: Sequence, b: Sequence, eq: Callable[[object, object], bool]) -> int:
    row = [0] * (len(b) + 1)
    for x in a:
        prev = 0
        for j, y in enumerate(b, 1):
            cur = row[j]
            row[j] = prev + 1 if eq(x, y) else max(row[j], row[j - 1])
            prev = cur
    return row[len(b)]


def lcs_length(a: Sequence, b: Sequence, eq: Callable[[object, object], bool] | None = None) -> int:
    """Length of the longest common subsequence, optionally under a predicate."""
    if not len(a) or not len(b):
        return 0
    if eq is not None:
        return _lcs_predicate(a, b, eq)
    return _lcs_bitparallel(a, b)


def containment(report: Sequence, other: Sequence,
                eq: Callable[[object, object], bool] | None = None) -> float:
    """C(R, X) = LCS(R, X) / |R|. NaN when either sequence is empty."""
    if not len(report) or not len(other):
        return float("nan")
    return lcs_length(report, other, eq) / len(report)


def multiset_overlap(a: Sequence[Hashable], b: Sequence[Hashable]) -> int:
    """Sum over token types of min(count in a, count in b)."""
    ca, cb = Counter(a), Counter(b)
    return sum(min(n, cb[k]) for k, n in ca.items())


def multiset_containment(report: Sequence[Hashable], other: Sequence[Hashable]) -> float:
    """C_ms(R, X) = sum_k min(R_k, X_k) / |R|. NaN when either is empty."""
    if not len(report) or not len(other):
        return float("nan")
    return multiset_overlap(report, other) / len(report)


class Encoder:
    """Maps hashable tokens to positive ints. Zero is reserved for 'no target'."""

    def __init__(self):
        self.ids: dict[Hashable, int] = {}

    def __call__(self, tokens: Sequence[Hashable]) -> np.ndarray:
        out = np.zeros(len(tokens), dtype=np.int32)
        for i, t in enumerate(tokens):
            if t is None:
                continue
            out[i] = self.ids.setdefault(t, len(self.ids) + 1)
        return out


def flatten(arrays: Sequence[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Concatenate arrays; returns (flat, offsets of length n + 1)."""
    lengths = np.fromiter((len(a) for a in arrays), dtype=np.int64, count=len(arrays))
    offsets = np.zeros(len(arrays) + 1, dtype=np.int64)
    offsets[1:] = np.cumsum(lengths)
    flat = (np.concatenate(arrays).astype(np.int32) if len(arrays) and offsets[-1]
            else np.zeros(0, dtype=np.int32))
    return flat, offsets


@njit
def _batch_kernel(a, a_lo, a_hi, b, b_lo, b_hi, a_t, b_t):
    n = len(a_lo)
    out = np.zeros(n, dtype=np.int32)
    width = 0
    for i in range(n):
        width = max(width, int(b_hi[i] - b_lo[i]))
    row = np.zeros(width + 1, dtype=np.int32)
    for i in range(n):
        m = int(b_hi[i] - b_lo[i])
        if a_hi[i] <= a_lo[i] or m <= 0:
            continue
        row[:m + 1] = 0
        for p in range(a_lo[i], a_hi[i]):
            prev = 0
            for j in range(1, m + 1):
                q = b_lo[i] + j - 1
                cur = row[j]
                if (a[p] == b[q]
                        and (a_t[p] == 0 or b_t[q] == 0 or a_t[p] == b_t[q])):
                    row[j] = prev + 1
                elif row[j - 1] > row[j]:
                    row[j] = row[j - 1]
                prev = cur
        out[i] = row[m]
    return out


def batch_lcs(a: np.ndarray, a_lo: np.ndarray, a_hi: np.ndarray,
              b: np.ndarray, b_lo: np.ndarray, b_hi: np.ndarray,
              a_target: np.ndarray | None = None,
              b_target: np.ndarray | None = None) -> np.ndarray:
    """Exact LCS for many (a[a_lo:a_hi], b[b_lo:b_hi]) pairs.

    Tokens match when equal and, if both targets are nonzero, the targets match.
    """
    a_t = np.zeros(len(a), dtype=np.int32) if a_target is None else a_target
    b_t = np.zeros(len(b), dtype=np.int32) if b_target is None else b_target
    return _batch_kernel(a, np.asarray(a_lo, dtype=np.int64), np.asarray(a_hi, dtype=np.int64),
                         b, np.asarray(b_lo, dtype=np.int64), np.asarray(b_hi, dtype=np.int64),
                         a_t, b_t)
