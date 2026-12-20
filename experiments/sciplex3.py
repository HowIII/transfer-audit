#!/usr/bin/env python3
"""Affine and RBF adapters on sci-Plex 3, for 4 to 64 anchors and 504 shuffles.

The affine adapter uses one draw of the anchors. The RBF adapter uses three draws at 32 anchors.
"""
import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import numpy as np

from transfer_audit import adapters, data, report, shuffle
from transfer_audit.audit import audit, multinomial_counts
from transfer_audit.losses import inverse_variance_weights

PAIRS = (("A549", "K562"), ("A549", "MCF7"), ("K562", "MCF7"))
ANCHORS = (4, 8, 16, 32, 64)
DRAWS = [(0, k) for k in ANCHORS] + [(1, 32), (2, 32)]
N_SHUFFLES = 504


@lru_cache(maxsize=1)
def load():
    return data.sciplex3()


def hash_order(names, indices, prefix):
    return np.array(sorted(indices, key=lambda i: (hashlib.sha256((prefix + names[i]).encode()).digest(), names[i])))


def shuffles(x_anchor, names, kind, source, destination, fold, draw, k):
    """Each shuffle and stratum has its own seed."""
    if kind == "global":
        groups = [np.arange(k)]
        prefix = f"null=global:pair={'--'.join(sorted((source, destination)))}"
    else:
        strength = np.sqrt(np.mean(x_anchor ** 2, axis=1))
        order = sorted(range(k), key=lambda i: (strength[i], names[i]))
        groups = np.array_split(order, min(10, k // 2))
        prefix = f"null=source_norm_stratified:direction={source}_to_{destination}"
    maps = np.empty((N_SHUFFLES, k), dtype=int)
    for m in range(N_SHUFFLES):
        for s, g in enumerate(groups):
            rng = shuffle.rng_from(f"E10_V1:{prefix}:fold={fold}:draw={draw}:k={k}:map={m}:stratum={s}")
            maps[m, g] = np.asarray(g)[shuffle.derangements([np.arange(len(g))], 1, rng)[0]]
    return maps


def run(job):
    pair, fold, draw, k = job
    responses, contexts, drugs = load()
    folds = shuffle.hash_folds(drugs, "E10_V1:fold:")
    train, held_out = np.flatnonzero(folds != fold), np.flatnonzero(folds == fold)
    anchors = hash_order(drugs, train, f"E10_V1:anchor:draw={draw}:")[:k]
    names = [drugs[i] for i in anchors]
    out = {}
    for source, destination in (pair, pair[::-1]):
        x, y = responses[contexts.index(source)], responses[contexts.index(destination)]
        x_a, y_a, x_e, y_e = x[anchors], y[anchors], x[held_out], y[held_out]
        weights = inverse_variance_weights(x[train])
        operator = adapters.rbf_operator(x_a, x_e, weights)
        maps = {kind: shuffles(x_a, names, kind, source.lower(), destination.lower(), fold, draw, k)
                for kind in ("stratified", "global")}
        for loss, w in (("weighted", weights), ("unweighted", np.ones_like(weights))):
            values = adapters.reference_losses(x_a, y_a, x_e, y_e, w)
            for kind, m in maps.items():
                values["rbf"], shuffled = adapters.rbf(x_a, y_a, x_e, y_e, w, m, operator=operator)
                values[f"rbf_{kind}"] = shuffled.mean(axis=0)
                if draw == 0:
                    values["affine"], shuffled = adapters.affine(x_a, y_a, x_e, y_e, w, 0.01, m)
                    values[f"affine_{kind}"] = shuffled.mean(axis=0)
            for key, value in values.items():
                out[loss, key] = out.get((loss, key), 0) + value
    return job, held_out, out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    _, _, drugs = load()
    totals = {}
    jobs = [(pair, fold, draw, k) for pair in PAIRS for draw, k in DRAWS for fold in range(5)]
    with ProcessPoolExecutor(args.workers) as pool:
        for (pair, fold, draw, k), held_out, out in pool.map(run, jobs):
            for (loss, key), values in out.items():
                totals.setdefault((pair, draw, k, loss, key), np.zeros(len(drugs)))[held_out] += values
    counts = multinomial_counts(len(drugs), shuffle.rng_from("E10_V1:drug-bootstrap"))
    summary, per_drug = [], []
    for pair in PAIRS:
        for loss in ("weighted", "unweighted"):
            for model, k, draws in ([(m, k, (0,)) for m in ("affine", "rbf") for k in ANCHORS] + [("rbf", 32, (0, 1, 2))]):
                keys = ("copy", "no_change", "mean", "shift", model, f"{model}_stratified", f"{model}_global")
                losses = {key: sum(totals[pair, d, k, loss, key] for d in draws) for key in keys}
                label = {"pair": "-".join(pair), "loss": loss, "model": model, "anchors": k, "draws": len(draws)}
                for kind in ("stratified", "global"):
                    summary.append(report.flat({**label, "shuffle": kind}, audit(losses, model, f"{model}_{kind}", counts)))
                if k == 32:
                    for i, drug in enumerate(drugs):
                        row = {"pair": label["pair"], "loss": loss, "method": model, "draws": len(draws), "drug": drug}
                        for key, v in losses.items():
                            row["model" if key == model else key.replace(f"{model}_", "shuffled_")] = float(v[i])
                        per_drug.append(row)
    report.write("sciplex3", "summary", summary)
    report.write("sciplex3", "losses", per_drug)


if __name__ == "__main__":
    main()
