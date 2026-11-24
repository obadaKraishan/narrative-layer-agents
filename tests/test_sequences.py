"""Tests for the exact LCS and the containment measures."""

import itertools
import pathlib
import random
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from src.sequences import (  # noqa: E402
    Encoder, batch_lcs, containment, flatten, lcs_length, multiset_containment, ratcliff_length,
)


def brute(a, b):
    for r in range(len(a), 0, -1):
        for idx in itertools.combinations(range(len(a)), r):
            sub = [a[i] for i in idx]
            it = iter(b)
            if all(x in it for x in sub):
                return r
    return 0


def rand_seq(rng, n, alphabet="abcd"):
    return [rng.choice(alphabet) for _ in range(rng.randint(0, n))]


def test_matches_brute_force():
    rng = random.Random(20260910)
    for _ in range(800):
        a, b = rand_seq(rng, 7), rand_seq(rng, 8)
        assert lcs_length(a, b) == brute(a, b)


def test_predicate_path_matches_plain_path():
    rng = random.Random(1)
    for _ in range(300):
        a, b = rand_seq(rng, 12), rand_seq(rng, 12)
        assert lcs_length(a, b, eq=lambda x, y: x == y) == lcs_length(a, b)


def test_batch_matches_single_calls():
    rng = random.Random(2)
    enc = Encoder()
    pairs = [(rand_seq(rng, 15), rand_seq(rng, 40)) for _ in range(400)]
    a_arrs, b_arrs = zip(*[(enc(x), enc(y)) for x, y in pairs])
    af, ao = flatten(a_arrs)
    bf, bo = flatten(b_arrs)
    got = batch_lcs(af, ao[:-1], ao[1:], bf, bo[:-1], bo[1:])
    assert got.tolist() == [lcs_length(x, y) for x, y in pairs]


def test_batch_target_predicate_equals_python_predicate():
    rng = random.Random(3)
    types = Encoder()
    tgts = Encoder()

    def unit():
        return rng.choice("ab"), rng.choice([None, "x.py", "y.py"])

    def eq(u, v):
        return u[0] == v[0] and (u[1] is None or v[1] is None or u[1] == v[1])

    for _ in range(300):
        a = [unit() for _ in range(rng.randint(1, 8))]
        b = [unit() for _ in range(rng.randint(1, 8))]
        af, bf = types([u[0] for u in a]), types([u[0] for u in b])
        at, bt = tgts([u[1] for u in a]), tgts([u[1] for u in b])
        got = batch_lcs(af, [0], [len(a)], bf, [0], [len(b)], at, bt)[0]
        assert got == lcs_length(a, b, eq=eq)


def test_subsequence_plan_forces_repair_nonpositive():
    rng = random.Random(4)
    for _ in range(1000):
        log = [rng.choice("abcd") for _ in range(rng.randint(1, 25))]
        keep = sorted(rng.sample(range(len(log)), rng.randint(1, len(log))))
        plan = [log[i] for i in keep]
        report = rand_seq(rng, 10) or ["a"]
        assert lcs_length(plan, log) == len(plan)
        assert lcs_length(report, plan) <= lcs_length(report, log)
        assert containment(report, plan) - containment(report, log) <= 0


def test_ratcliff_undercounts_on_a_known_case():
    a, b = list("axbycz"), list("zabc")
    assert ratcliff_length(a, b) <= lcs_length(a, b)
    assert any(ratcliff_length(x, y) < lcs_length(x, y)
               for x, y in [(list("abcbdab"), list("bdcaba")), (list("axbxc"), list("cabxx"))])


def test_containment_and_multiset():
    assert containment(["a", "b"], ["b", "a"]) == 0.5
    assert multiset_containment(["a", "b"], ["b", "a"]) == 1.0
    assert np.isnan(containment([], ["a"]))
    assert np.isnan(multiset_containment(["a"], []))


def test_empty_batch_entries_score_zero():
    got = batch_lcs(np.array([1], dtype=np.int32), [0, 0], [0, 1],
                    np.array([1], dtype=np.int32), [0, 0], [1, 0])
    assert got.tolist() == [0, 0]
