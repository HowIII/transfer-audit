#!/usr/bin/env python3
"""Expression, STATE and Tahoe ridge on the CRISPRi datasets.

One ridge head is fitted jointly on the anchors of all four directions. The script runs 4 to 64
anchors at penalty 1 and nine penalties at 32 anchors, with 504 shuffles each.
"""
import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from transfer_audit import adapters, data, report, shuffle
from transfer_audit.audit import audit, multinomial_counts
from transfer_audit.losses import inverse_variance_weights

SEED, FOLD_SEED = 20260713, 20260710
N_SHUFFLES = 504
ANCHORS = (4, 8, 16, 32, 64)
PENALTIES = (0.1, 1, 10, 100, 300, 1000, 3000, 10000, 30000)
TASKS = [(dataset, *lines) for dataset, pairs in data.DIRECTIONS.items() for lines in pairs]
ENCODER_BLOCKS = [(0, 2048), (2048, 4096), (4096, 6144)]
SETTINGS = ([(model, k, 1) for model in ("expression", "tahoe") for k in ANCHORS] + [("state", 32, 1)]
            + [(model, 32, p) for model in ("expression", "tahoe") for p in PENALTIES if p != 1])


def fold_assignment():
    """Folds over the union of the two datasets, because all directions share one head."""
    names = sorted(set().union(*(data.perturbations(d) for d in data.DIRECTIONS)))
    folds = dict(zip(names, shuffle.hash_folds(names, f"{FOLD_SEED}:")))
    return {d: np.array([folds[n] for n in data.perturbations(d)]) for d in data.DIRECTIONS}


def anchors_for(dataset, train, fold, k):
    return shuffle.rng_from(f"{SEED}:E6:anchor-order:{dataset}:{fold}:0").permutation(train)[:k]


def maps_for(x_anchor, dataset, source, destination, fold, k, n_maps=N_SHUFFLES):
    return {"global": shuffle.derangements([np.arange(k)], n_maps, shuffle.rng_from(
                f"{SEED}:E6:full:global-null:{dataset}:{fold}:0:{k}")),
            "stratified": shuffle.derangements(shuffle.strength_strata(x_anchor), n_maps, shuffle.rng_from(
                f"{SEED}:E6:full:source-norm-null:{dataset}:{source}_to_{destination}:{fold}:0:{k}"))}


def run(fold):
    directions = [data.crispri(*t) for t in TASKS]
    folds = fold_assignment()
    split = [(np.flatnonzero(folds[t[0]] != fold), np.flatnonzero(folds[t[0]] == fold)) for t in TASKS]
    held_out = [s[1] for s in split]
    weights = [inverse_variance_weights(d["x"][train]) for d, (train, _) in zip(directions, split)]
    own = [d["own"][h] for d, h in zip(directions, held_out)]
    features = {"expression": [[d["x"], d["x"]] for d in directions]}
    for encoder in ("state", "tahoe"):
        features[encoder] = []
        for d, t in zip(directions, TASKS):
            names, f = data.encoder_features(encoder, *t[1:])
            assert names == d["names"]
            features[encoder].append(f)

    out = {}

    def add(direction, loss, k, penalty, key, values):
        index = (direction, loss, k, penalty, key)
        out[index] = out.get(index, 0) + values

    for k in ANCHORS:
        anchors = [anchors_for(t[0], train, fold, k) for t, (train, _) in zip(TASKS, split)]
        maps = [maps_for(d["x"][a], *t, fold, k) for d, a, t in zip(directions, anchors, TASKS)]
        for fit, score in ((0, 1), (1, 0)):
            y_anchor = [d["y"][fit][a] for d, a in zip(directions, anchors)]
            y_eval = [d["y"][score][h] for d, h in zip(directions, held_out)]
            for loss in ("weighted", "unweighted"):
                w = weights if loss == "weighted" else [np.ones_like(v) for v in weights]
                for i, d in enumerate(directions):
                    reference = adapters.reference_losses(d["x"][anchors[i]], y_anchor[i], d["x"][held_out[i]],
                                                          y_eval[i], w[i], own[i])
                    for key, values in reference.items():
                        add(i, loss, k, None, key, values)
                for model in features:
                    penalties = [p for m, n, p in SETTINGS if (m, n) == (model, k)]
                    if not penalties:
                        continue
                    f = [v[fit] for v in features[model]]
                    ridge = adapters.JointRidge([v[a] for v, a in zip(f, anchors)], [v[h] for v, h in zip(f, held_out)],
                                                1, None if model == "expression" else ENCODER_BLOCKS)
                    scorer = ridge.scorer(y_anchor, y_eval, w, own)
                    for p in penalties:
                        ridge.set_penalty(p)
                        for i, values in enumerate(scorer()):
                            add(i, loss, k, p, model, values[0])
                        for kind in ("stratified", "global"):
                            for i, values in enumerate(scorer([m[kind] for m in maps])):
                                add(i, loss, k, p, f"{model}_{kind}", values.mean(axis=0))
    return held_out, out


def bootstrap(dataset, n, penalty_path):
    """The penalty path and the results at penalty 1 were analysed with separate bootstrap draws."""
    if penalty_path:
        seed = int.from_bytes(hashlib.sha256(f"E6_LEVERAGE_BOOT_V1|{dataset}|{n}".encode()).digest()[:8], "little")
        return multinomial_counts(n, np.random.default_rng(seed))
    draws = shuffle.rng_from(f"{SEED}:E6:Tahoe:conditional-target-bootstrap:{dataset}").integers(0, n, size=(1000, n))
    return np.stack([np.bincount(row, minlength=n) for row in draws]).astype(float)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    totals = {}
    with ProcessPoolExecutor(args.workers) as pool:
        for held_out, out in pool.map(run, range(5)):
            for key, values in out.items():
                n = len(data.perturbations(TASKS[key[0]][0]))
                totals.setdefault(key, np.zeros(n))[held_out[key[0]]] += values

    summary, per_perturbation = [], []
    for dataset in data.DIRECTIONS:
        names = np.array(data.perturbations(dataset))
        rank = np.argsort(np.argsort(names))
        counts = {path: bootstrap(dataset, len(names), path)[:, rank] for path in (False, True)}
        tasks = [i for i, t in enumerate(TASKS) if t[0] == dataset]
        for scope, use in [(f"{TASKS[i][1]}_to_{TASKS[i][2]}", [i]) for i in tasks] + [("both", tasks)]:
            for loss in ("weighted", "unweighted"):
                for model, k, penalty in SETTINGS:
                    losses = {key: sum(totals[i, loss, k, None, key] for i in use)
                              for key in ("copy", "no_change", "mean", "shift")}
                    for key in (model, f"{model}_stratified", f"{model}_global"):
                        losses[key] = sum(totals[i, loss, k, penalty, key] for i in use)
                    paths = [False, True] if k == 32 and model != "state" else [False]
                    for path in paths:
                        if not path and penalty != 1:
                            continue
                        for kind in ("stratified", "global"):
                            summary.append(report.flat(
                                {"experiment": "penalty_path" if path else "anchors", "dataset": dataset,
                                 "direction": scope, "loss": loss, "model": model, "anchors": k,
                                 "penalty": penalty, "shuffle": kind},
                                audit(losses, model, f"{model}_{kind}", counts[path])))
                    if scope != "both" and k == 32 and penalty == 1:
                        per_perturbation += [{"dataset": dataset, "direction": scope, "loss": loss, "method": model,
                                              "perturbation": n, **{("model" if key == model else key.replace(
                                                  f"{model}_", "shuffled_")): float(v[j]) for key, v in losses.items()}}
                                             for j, n in enumerate(names)]
    report.write("crispri_ridge", "summary", summary)
    report.write("crispri_ridge", "losses", per_perturbation)


if __name__ == "__main__":
    main()
