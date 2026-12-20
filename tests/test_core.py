"""Tests on small synthetic data. The fast scoring of shuffles is compared with refitting each shuffle."""
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
import pytest

from transfer_audit import adapters, shuffle
from transfer_audit.audit import audit, multinomial_counts
from transfer_audit.losses import inverse_variance_weights, loss

RESULTS = Path(__file__).resolve().parents[1] / "results"


@pytest.fixture
def problem():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(30, 40)) * rng.uniform(0.2, 2, 40)
    y = 0.5 * x + rng.normal(size=40) + 0.5 * rng.normal(size=x.shape)
    x_a, y_a, x_e, y_e = x[:16], y[:16], x[16:], y[16:]
    maps = shuffle.derangements(shuffle.strength_strata(x_a), 5, rng)
    return x_a, y_a, x_e, y_e, inverse_variance_weights(x_a), maps, rng.integers(0, 40, len(x_e))


def test_shuffles_stay_in_their_stratum(problem):
    x_a, maps = problem[0], problem[5]
    stratum = np.empty(len(x_a), dtype=int)
    for i, group in enumerate(shuffle.strength_strata(x_a)):
        stratum[group] = i
    assert np.all(maps != np.arange(len(x_a)))
    assert np.all(stratum[maps] == stratum)
    assert np.all(np.sort(maps, axis=1) == np.arange(len(x_a)))


def test_folds_are_balanced_and_depend_on_names_only():
    names = [f"gene{i}" for i in range(23)]
    folds = dict(zip(names, shuffle.hash_folds(names, "seed:")))
    assert sorted(np.bincount(list(folds.values()))) == [4, 4, 5, 5, 5]
    assert dict(zip(names[::-1], shuffle.hash_folds(names[::-1], "seed:"))) == folds


def test_affine_shuffles_equal_refits(problem):
    x_a, y_a, x_e, y_e, w, maps, own = problem
    correct, shuffled = adapters.affine(x_a, y_a, x_e, y_e, w, 0.3, maps, own)
    for value, m in zip([correct, *shuffled], [np.arange(len(x_a)), *maps]):
        b = adapters.affine_slopes(x_a, y_a[m], 0.3)
        prediction = x_e + (y_a - x_a).mean(axis=0) + b * (x_e - x_a.mean(axis=0))
        np.testing.assert_allclose(value, loss(prediction, y_e, w, own), rtol=1e-10)


def test_rbf_shuffles_equal_refits(problem):
    x_a, y_a, x_e, y_e, w, maps, own = problem
    correct, shuffled = adapters.rbf(x_a, y_a, x_e, y_e, w, maps, own)
    operator = adapters.rbf_operator(x_a, x_e, w)
    for value, m in zip([correct, *shuffled], [np.arange(len(x_a)), *maps]):
        residual = y_a[m] - x_a
        prediction = x_e + residual.mean(axis=0) + operator @ (residual - residual.mean(axis=0))
        np.testing.assert_allclose(value, loss(prediction, y_e, w, own), rtol=1e-10)


def test_joint_ridge_shuffles_equal_refits(problem):
    x_a, y_a, x_e, y_e, w, maps, own = problem
    ridge = adapters.JointRidge([x_a, 2 * x_a + 1], [x_e, 2 * x_e + 1], 3.0)
    shuffled = ridge.scorer([y_a, -y_a], [y_e, -y_e], [w, w], [own, own])([maps, maps[::-1]])
    for s, (first, second) in enumerate(zip(maps, maps[::-1])):
        refit = ridge.scorer([y_a[first], -y_a[second]], [y_e, -y_e], [w, w], [own, own])()
        for direction in range(2):
            np.testing.assert_allclose(shuffled[direction][s], refit[direction][0], rtol=1e-10)


def test_parts_of_the_gain():
    losses = {"copy": np.array([6.0, 4.0]), "no_change": np.array([5.0, 3.0]), "mean": np.array([4.0, 2.0]),
              "model": np.array([3.0, 2.0]), "shuffled": np.array([4.5, 2.5])}
    parts = audit(losses, "model", "shuffled", multinomial_counts(2, np.random.default_rng(0)))
    assert parts["G"]["value"] == pytest.approx(50)
    assert parts["no_change"]["value"] == pytest.approx(20)
    assert parts["mean"]["value"] + parts["U"]["value"] == pytest.approx(parts["G"]["value"])
    assert parts["G_shuffled"]["value"] + parts["I"]["value"] == pytest.approx(parts["G"]["value"])
    assert parts["T"]["value"] == pytest.approx(10)


@pytest.mark.parametrize("experiment, label, model, shuffled, where", [
    ("crispri_affine_rbf", None, "rbf", "rbf_stratified", {"model": "rbf", "shuffle": "stratified"}),
    ("crispri_ridge", "method", "model", "shuffled_global", {"shuffle": "global", "experiment": "anchors", "anchors": "32"}),
    ("sciplex3", "method", "model", "shuffled_stratified", {"shuffle": "stratified", "anchors": "32"})])
def test_summaries_agree_with_the_losses_per_perturbation(experiment, label, model, shuffled, where):
    def rows(name):
        with (RESULTS / experiment / f"{name}.csv").open() as f:
            return list(csv.DictReader(f))

    keys = [k for k in ("dataset", "direction", "pair", "loss", "draws") if k in rows("losses")[0]]
    totals = defaultdict(lambda: np.zeros(3))
    for r in rows("losses"):
        totals[(r[label] if label else model, *(r[k] for k in keys))] += [float(r[k]) for k in ("copy", model, shuffled)]
    compared = 0
    for r in rows("summary"):
        key = (r["model"], *(r[k] for k in keys))
        if key in totals and all(r[k] == v for k, v in where.items()):
            copy, fitted, broken = totals[key]
            assert float(r["G"]) == pytest.approx(100 * (copy - fitted) / copy, abs=1e-3)
            assert float(r["I"]) == pytest.approx(100 * (broken - fitted) / copy, abs=1e-3)
            compared += 1
    assert compared == len(totals)
