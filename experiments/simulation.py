#!/usr/bin/env python3
"""Simulated destination responses for which the transferable signal is known.

`no_signal`: a constant shift plus noise, so the responses are exchangeable across perturbations.
`constant_shift`: the source response plus a constant shift and noise, so no model can improve on the shift.
`signal_half`, `signal_one`: as `constant_shift`, plus a rank-one signal computed from the source response with
strength 0.5 or 1. A predictor that knows the signal improves on the shift; `oracle_gain_over_shift` is that gain.
Both use the measured source responses of one fold with 32 anchors. The reference is the source
response plus the shift estimated from the anchors, and losses are divided by the loss of Source copy.
"""
import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from crispri_ridge import ENCODER_BLOCKS, TASKS, anchors_for, fold_assignment, maps_for
from transfer_audit import adapters, data, report, shuffle
from transfer_audit.losses import LinearLoss, inverse_variance_weights

FOLD, K, N_SHUFFLES, N_DATASETS = 0, 32, 100, 200
NOISE_RANK, NOISE_SCALE = 32, 0.5
MODELS, PENALTIES = ("expression", "tahoe"), (1, 1000)
HALVES = ((0, 1), (1, 0))  # (fit, score): both assignments of the control halves
SCENARIOS = {"no_signal": "g0", "constant_shift": "g1", "signal_half": "g2_lambda_0p5", "signal_one": "g2_lambda_1"}
STRENGTH = {"signal_half": 0.5, "signal_one": 1.0}  # second entry of SCENARIOS: name used in the random seeds
NAMES = [f"{source}_to_{destination}" for _, source, destination in TASKS]


def seed(*parts):
    return shuffle.seed_from("|".join(map(str, ("E12_KNOWN_TRUTH_TWO_AXIS_V1", *parts))))


def noise_and_shift(x_anchor):
    """Noise directions, shifts and signal directions, from the singular vectors of the centered source anchors."""
    centered = np.vstack([x - x.mean(axis=0) for x in x_anchor])
    _, singular, vectors = np.linalg.svd(centered, full_matrices=False)
    largest = np.argmax(np.abs(vectors), axis=1)
    vectors = vectors * np.where(vectors[np.arange(len(vectors)), largest] < 0, -1.0, 1.0)[:, None]
    scale = singular / np.sqrt(len(x_anchor) * (K - 1))
    use = slice(2, 2 + NOISE_RANK)
    sign = [-1.0 if hashlib.sha256(name.encode()).digest()[0] & 1 else 1.0 for name in NAMES]
    last = 2 + NOISE_RANK
    return scale[use, None] * vectors[use], [s * scale[last] * vectors[last] for s in sign], vectors[0], vectors[1]


def run(job):
    scenario, model, penalty = job
    directions = [data.crispri(*t) for t in TASKS]
    folds = fold_assignment()
    train = [np.flatnonzero(folds[t[0]] != FOLD) for t in TASKS]
    held_out = [np.flatnonzero(folds[t[0]] == FOLD) for t in TASKS]
    anchors = [anchors_for(t[0], i, FOLD, K) for t, i in zip(TASKS, train)]
    x = [d["x"].astype(float) for d in directions]
    weights = [inverse_variance_weights(v[i]) for v, i in zip(x, train)]
    own = [d["own"][h] for d, h in zip(directions, held_out)]
    maps = [maps_for(d["x"][a], *t, FOLD, K) for d, a, t in zip(directions, anchors, TASKS)]
    first = np.arange(len(TASKS)) * K
    joint = {kind: np.concatenate([m[kind][:N_SHUFFLES] + s for m, s in zip(maps, first)], axis=1)
             for kind in ("stratified", "global")}

    basis, shifts, read, write = noise_and_shift([v[a] for v, a in zip(x, anchors)])
    if scenario == "no_signal":
        expected = [np.broadcast_to(s, v.shape) for v, s in zip(x, shifts)]
    else:
        # The signal reads the source response along the first singular direction and writes it along the second.
        strength = STRENGTH.get(scenario, 0.0)
        expected = [v + s + strength * ((v - v[a].mean(axis=0)) @ read)[:, None] * write[None]
                    for v, s, a in zip(x, shifts, anchors)]
    y_a = [v[a] for v, a in zip(expected, anchors)]
    y_e = [v[h] for v, h in zip(expected, held_out)]
    # Every prediction error is linear in the centered expected anchor responses and the noise basis.
    rows = np.vstack([v - v.mean(axis=0) for v in y_a] + [basis])
    ridge_loss = [LinearLoss(np.broadcast_to(a.mean(axis=0), e.shape), rows, e, w, o)
                  for a, e, w, o in zip(y_a, y_e, weights, own)]
    copy_loss = [LinearLoss(v[h], basis, e, w, o) for v, h, e, w, o in zip(x, held_out, y_e, weights, own)]
    shift_loss = [LinearLoss(v[h] + a.mean(axis=0) - v[i].mean(axis=0), basis, e, w, o)
                  for v, h, i, a, e, w, o in zip(x, held_out, anchors, y_a, y_e, weights, own)]

    # Loss that a predictor knowing the true shift, but not the signal, adds over the expected responses.
    # Counted once for each assignment of the halves, as the other totals are.
    oracle = {name: len(HALVES) * LinearLoss(v[h] + s, basis, e, w, o).constant.sum()
              for name, v, h, s, e, w, o in zip(NAMES, x, held_out, shifts, y_e, weights, own)}
    totals = {(name, key): np.zeros(N_DATASETS) for name in NAMES for key in ("copy", "shift", "model")}
    totals.update({(name, kind): np.zeros((N_DATASETS, N_SHUFFLES)) for name in NAMES for kind in joint})
    for fit, score in HALVES:
        features = x if model == "expression" else [data.encoder_features(model, *t[1:])[1][fit] for t in TASKS]
        ridge = adapters.JointRidge([f[a] for f, a in zip(features, anchors)],
                                    [f[h] for f, h in zip(features, held_out)],
                                    penalty, None if model == "expression" else ENCODER_BLOCKS)
        operators = [{"model": op[None], **{kind: adapters.permute_columns(op, m) for kind, m in joint.items()}}
                     for op in ridge.operators]
        for r in range(N_DATASETS):
            noise = [[NOISE_SCALE * np.random.default_rng(seed("noise", SCENARIOS[scenario], r, name, "ab"[half]))
                      .standard_normal((len(v), NOISE_RANK)) for half in (fit, score)] for name, v in zip(NAMES, x)]
            noise_a = [n[0][a] for n, a in zip(noise, anchors)]
            noise_e = [n[1][h] for n, h in zip(noise, held_out)]
            centered = np.vstack([n - n.mean(axis=0) for n in noise_a])
            for i, name in enumerate(NAMES):
                error = noise_a[i].mean(axis=0) - noise_e[i]
                totals[name, "copy"][r] += copy_loss[i](-noise_e[i]).sum()
                totals[name, "shift"][r] += shift_loss[i](error).sum()
                for key, op in operators[i].items():
                    coefficients = np.concatenate([op, error + op @ centered], axis=-1)
                    totals[name, key][r] += np.squeeze(ridge_loss[i](coefficients).sum(axis=-1))
    return job, totals, oracle


def simultaneous_intervals(series):
    """Intervals for the mean of every row that hold jointly with 95% coverage (bootstrap of the maximum t)."""
    n = series.shape[1]
    mean, error = series.mean(axis=1), series.std(axis=1, ddof=1) / np.sqrt(n)
    rng = np.random.default_rng(seed("g0", "simultaneous_bootstrap"))
    counts = rng.multinomial(n, np.full(n, 1 / n), size=20000)
    t = np.abs(counts @ (series - mean[:, None]).T / n / error).max(axis=1)
    critical = np.quantile(t, 0.95)
    return mean - critical * error, mean + critical * error


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    scopes = {name: [name] for name in NAMES}
    scopes.update({dataset: [n for n, t in zip(NAMES, TASKS) if t[0] == dataset] for dataset in data.DIRECTIONS})
    jobs = [(s, m, p) for s in SCENARIOS for m in MODELS for p in PENALTIES]
    rows, dependence = [], []
    with ProcessPoolExecutor(args.workers) as pool:
        for (scenario, model, penalty), totals, oracle in pool.map(run, jobs):
            for scope, names in scopes.items():
                t = {key: sum(totals[name, key] for name in names) for key in ("copy", "shift", "model", "stratified", "global")}
                oracle_gain = 100 * sum(oracle[name] for name in names) / t["copy"].mean()
                for kind in ("stratified", "global"):
                    gain = 100 * (t["shift"] - t["model"]) / t["copy"]
                    drop = 100 * (t[kind].mean(axis=1) - t["model"]) / t["copy"]
                    rank = (1 + (t[kind] <= t["model"][:, None]).sum(axis=1)) / (N_SHUFFLES + 1)
                    half = 1.96 * drop.std(ddof=1) / np.sqrt(N_DATASETS)
                    rows.append({"scenario": scenario, "model": model, "penalty": penalty, "scope": scope, "shuffle": kind,
                                 "gain_over_shift": gain.mean(), "largest_gain_over_shift": gain.max(),
                                 "I": drop.mean(), "I_low": drop.mean() - half, "I_high": drop.mean() + half,
                                 "rejection_rate": np.mean(rank <= 0.05),
                                 "oracle_gain_over_shift": np.nan if scenario == "no_signal" else oracle_gain})
                    dependence.append(drop)
    # The intervals of the scenario without signal are simultaneous over all of its rows.
    use = [i for i, r in enumerate(rows) if r["scenario"] == "no_signal"]
    low, high = simultaneous_intervals(np.array([dependence[i] for i in use]))
    for i, a, b in zip(use, low, high):
        rows[i].update(I_low=a, I_high=b)
    report.write("simulation", "summary", rows)


if __name__ == "__main__":
    main()
