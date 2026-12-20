#!/usr/bin/env python3
"""Affine and RBF adapters on the CRISPRi datasets.

  python experiments/crispri_affine_rbf.py                 32 anchors, ten draws per fold
  python experiments/crispri_affine_rbf.py --all-anchors   every perturbation outside the evaluated fold
  python experiments/crispri_affine_rbf.py --penalty 0.01  32 anchors, affine adapter with another penalty

By default the affine adapter has the same penalty per anchor with 32 anchors as with all anchors,
where the penalty is 0.01.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from transfer_audit import adapters, data, report, shuffle
from transfer_audit.audit import audit, multinomial_counts
from transfer_audit.losses import inverse_variance_weights

SEED, FOLD_SEED, BOOTSTRAP_SEED = 20260713, 20260710, 20260929
N_ANCHORS, N_DRAWS, N_SHUFFLES = 32, 10, 100
TASKS = [(dataset, *lines) for dataset, pairs in data.DIRECTIONS.items() for lines in pairs]


def anchors_and_maps(d, dataset, source, destination, train, fold, draw):
    key = f"{dataset}:{fold}:{draw}"
    anchors = shuffle.rng_from(f"{SEED}:E3:anchor-order:{key}").permutation(train)[:N_ANCHORS]
    direction = f"{source}_to_{destination}"
    return anchors, {
        "stratified": shuffle.derangements(
            shuffle.strength_strata(d["x"][anchors]), N_SHUFFLES, shuffle.rng_from(
                f"{SEED}:E3:anchor-norm-stratified-null:{dataset}:{direction}:{fold}:{draw}:{N_ANCHORS}")),
        "global": shuffle.derangements(
            [np.arange(N_ANCHORS)], N_SHUFFLES,
            shuffle.rng_from(f"{SEED}:E3:global-null:{key}:{N_ANCHORS}"))}


def rotations(d, task, train, fold):
    """Shuffles for the fits on all available perturbations: a random rotation within each stratum."""
    maps = {}
    for name, n_strata in (("stratified", 10), ("global", 1)):
        groups = shuffle.strength_strata(d["x"][train], n_strata)
        maps[name] = np.empty((N_SHUFFLES, len(train)), dtype=int)
        for m in range(N_SHUFFLES):
            rng = np.random.default_rng(FOLD_SEED + 10_000_019 * task + 100_003 * fold + 1_009 * m)
            for g in groups:
                maps[name][m, g] = np.roll(g, int(rng.integers(1, len(g))))
    return maps


def fold_losses(d, train, held_out, anchors, maps, penalty, with_rbf):
    """Losses of the references and adapters on the held-out perturbations, summed over the two control halves."""
    x, own = d["x"], d["own"][held_out]
    weights = inverse_variance_weights(x[train])
    out, slopes = {}, []
    for fit, score in ((0, 1), (1, 0)):
        x_a, y_a, x_e, y_e = x[anchors], d["y"][fit][anchors], x[held_out], d["y"][score][held_out]
        for name, w in (("weighted", weights), ("unweighted", np.ones_like(weights))):
            values = adapters.reference_losses(x_a, y_a, x_e, y_e, w, own)
            for kind, m in maps.items():
                values["affine"], shuffled = adapters.affine(x_a, y_a, x_e, y_e, w, penalty, m, own)
                values[f"affine_{kind}"] = shuffled.mean(axis=0)
            if with_rbf:
                # The kernel always uses the inverse-variance weights; only the loss changes.
                operator = adapters.rbf_operator(x_a, x_e, weights)
                for kind, m in maps.items():
                    values["rbf"], shuffled = adapters.rbf(x_a, y_a, x_e, y_e, w, m, own, operator=operator)
                    values[f"rbf_{kind}"] = shuffled.mean(axis=0)
            for key, value in values.items():
                out[name, key] = out.get((name, key), 0) + value
        slopes.append([adapters.affine_slopes(x_a, y_a, penalty).mean(),
                       adapters.affine_slopes(x_a, y_a, penalty, maps["stratified"]).mean()])
    return out, np.mean(slopes, axis=0)


def run(job):
    task, fold, draw, penalty, with_rbf = job
    dataset, source, destination = TASKS[task]
    d = data.crispri(dataset, source, destination)
    folds = shuffle.hash_folds(d["names"], f"{FOLD_SEED}:")
    train, held_out = np.flatnonzero(folds != fold), np.flatnonzero(folds == fold)
    if draw is None:
        anchors, maps = train, rotations(d, task, train, fold)
        penalty = penalty or 0.01
    else:
        anchors, maps = anchors_and_maps(d, dataset, source, destination, train, fold, draw)
        penalty = penalty or 0.01 * N_ANCHORS / len(train)
    return job, held_out, *fold_losses(d, train, held_out, anchors, maps, penalty, with_rbf)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--all-anchors", action="store_true")
    parser.add_argument("--penalty", type=float)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    draws = [None] if args.all_anchors else range(N_DRAWS)
    models = ["affine"] if args.all_anchors or args.penalty else ["affine", "rbf"]
    experiment = "crispri_all_anchors" if args.all_anchors else "crispri_affine_rbf"
    if args.penalty:
        experiment += f"_penalty_{args.penalty:g}"

    totals, slopes = {}, {}
    with ProcessPoolExecutor(args.workers) as pool:
        for (task, fold, draw, *_), held_out, out, slope in pool.map(
                run, [(t, f, d, args.penalty, "rbf" in models) for t in range(len(TASKS)) for f in range(5) for d in draws]):
            n = len(data.perturbations(TASKS[task][0]))
            for key, value in out.items():
                totals.setdefault((task, draw, *key), np.zeros(n))[held_out] += value
            slopes.setdefault(task, []).append(slope)

    rng = np.random.Generator(np.random.PCG64(BOOTSTRAP_SEED))
    summary, per_draw, per_perturbation = [], [], []
    for dataset in data.DIRECTIONS:
        names = np.array(data.perturbations(dataset))
        tasks = [t for t, v in enumerate(TASKS) if v[0] == dataset]
        for name in ("weighted", "unweighted"):
            counts = multinomial_counts(len(names), rng)[:, np.argsort(np.argsort(names))]
            keys = [k[3] for k in totals if k[:3] == (tasks[0], draws[0], name)]
            for scope, use in [(f"{TASKS[t][1]}_to_{TASKS[t][2]}", [t]) for t in tasks] + [("both", tasks)]:
                def losses(which):
                    return {k: sum(totals[t, d, name, k] for t in use for d in which) for k in keys}
                label = {"dataset": dataset, "direction": scope, "loss": name}
                for model in models:
                    for kind in ("stratified", "global"):
                        row = {**label, "model": model, "shuffle": kind}
                        pooled = losses(draws)
                        summary.append(report.flat(row, audit(pooled, model, f"{model}_{kind}", counts)))
                        if not args.all_anchors:
                            per_draw += [report.flat({**row, "draw": d}, audit(losses([d]), model, f"{model}_{kind}"))
                                         for d in draws]
                if scope != "both":
                    pooled = losses(draws)
                    per_perturbation += [{**label, "perturbation": n, **{k: float(pooled[k][i]) for k in keys}}
                                         for i, n in enumerate(names)]
    report.write(experiment, "summary", summary)
    report.write(experiment, "losses", per_perturbation)
    if per_draw:
        report.write(experiment, "draws", per_draw)
    report.write(experiment, "slopes", [
        {"direction": f"{TASKS[t][1]}_to_{TASKS[t][2]}", "mean_slope": float(np.mean(s, axis=0)[0]),
         "mean_slope_shuffled": float(np.mean(s, axis=0)[1])} for t, s in slopes.items()])


if __name__ == "__main__":
    main()
