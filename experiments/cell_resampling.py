#!/usr/bin/env python3
"""Affine and RBF adapters on the CRISPRi datasets after resampling the measured cells 20 times.

Perturbed cells are resampled with replacement within each perturbation and GEM group, and control cells
within each GEM group and control half. The folds and the first draw of the 32 anchors stay fixed, and
the affine penalty is 0.01.

  python experiments/cell_resampling.py resample replogle_concat.h5ad --line k562    also rpe1, hepg2, jurkat
  python experiments/cell_resampling.py fit
"""
import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from crispri_affine_rbf import FOLD_SEED, TASKS, anchors_and_maps, fold_losses
from transfer_audit import data, report, shuffle
from transfer_audit.audit import audit

N_RESAMPLES, N_SHUFFLES, PENALTY = 20, 100, 0.01
SEED = "KDD-P3-cell-bootstrap-v2-20260929"
FOLDER = data.DATA / "crispri_resampled"


def draw(rows, *key):
    rng = shuffle.rng_from(":".join(map(str, (SEED, *key))))
    return rows[rng.integers(0, len(rows), size=len(rows))]


def resample(path, line):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data_preparation"))
    import crispri_cells

    cells = crispri_cells.annotations(path, line)
    x = crispri_cells.expression(path, cells)
    halves = crispri_cells.control_halves(cells)
    names = data.perturbations(crispri_cells.LINES[line])
    groups = []
    for name in names:
        rows = np.flatnonzero(cells["codes"] == cells["names"].index(name))
        groups.append({gem: rows[cells["gems"][rows] == gem] for gem in sorted(halves) if np.any(cells["gems"][rows] == gem)})
    FOLDER.mkdir(parents=True, exist_ok=True)
    for i in range(N_RESAMPLES):
        control = {gem: [x[draw(rows, "ntc", i, line, gem, h)].mean(axis=0, dtype=float).astype(np.float32)
                         for h, rows in enumerate(pools)] for gem, pools in halves.items()}
        y = np.empty((2, len(names), x.shape[1]), dtype=np.float32)
        for t, (name, by_gem) in enumerate(zip(names, groups)):
            mean = {gem: x[draw(rows, "pert", i, line, name, gem)].mean(axis=0, dtype=float) for gem, rows in by_gem.items()}
            for h in range(2):
                difference = np.stack([(mean[gem] - control[gem][h]).astype(np.float32) for gem in by_gem])
                y[h, t] = np.average(difference, axis=0, weights=[float(len(r)) for r in by_gem.values()])
        np.save(FOLDER / f"{line}_{i:02d}.npy", y)
        print(line, "resample", i, flush=True)


def run(job):
    task, fold, i = job
    dataset, source, destination = TASKS[task]
    d = dict(data.crispri(dataset, source, destination))
    folds = shuffle.hash_folds(d["names"], f"{FOLD_SEED}:")
    train, held_out = np.flatnonzero(folds != fold), np.flatnonzero(folds == fold)
    anchors, maps = anchors_and_maps(d, dataset, source, destination, train, fold, 0)
    x = np.load(FOLDER / f"{source}_{i:02d}.npy").astype(float)
    d["x"] = 0.5 * (x[0] + x[1])
    d["y"] = list(np.load(FOLDER / f"{destination}_{i:02d}.npy").astype(float))
    # The strata follow the resampled source responses.
    rng = shuffle.rng_from(f"{SEED}:map:strat:{dataset}:{source}_to_{destination}:{fold}")
    maps["stratified"] = shuffle.derangements(shuffle.strength_strata(d["x"][anchors]), N_SHUFFLES, rng)
    out, _ = fold_losses(d, train, held_out, anchors, maps, PENALTY, with_rbf=True)
    return job, {key: float(value.sum()) for key, value in out.items()}


def fit(workers):
    totals = {}
    jobs = [(t, f, i) for t in range(len(TASKS)) for f in range(5) for i in range(N_RESAMPLES)]
    with ProcessPoolExecutor(workers) as pool:
        for (task, _, i), out in pool.map(run, jobs):
            for (loss, key), value in out.items():
                totals[task, i, loss, key] = totals.get((task, i, loss, key), 0) + value
    rows = []
    for dataset in data.DIRECTIONS:
        tasks = [t for t, v in enumerate(TASKS) if v[0] == dataset]
        for scope, use in [(f"{TASKS[t][1]}_to_{TASKS[t][2]}", [t]) for t in tasks] + [("both", tasks)]:
            for loss in ("weighted", "unweighted"):
                for model in ("affine", "rbf"):
                    for kind in ("stratified", "global"):
                        for i in range(N_RESAMPLES):
                            losses = {key: np.array([sum(totals[t, i, loss, key] for t in use)])
                                      for key in ("copy", "no_change", "mean", "shift", model, f"{model}_{kind}")}
                            rows.append(report.flat({"dataset": dataset, "direction": scope, "loss": loss, "model": model,
                                                     "shuffle": kind, "resample": i}, audit(losses, model, f"{model}_{kind}")))
    report.write("cell_resampling", "resamples", rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser("resample")
    command.add_argument("h5ad", type=Path)
    command.add_argument("--line", choices=("k562", "rpe1", "hepg2", "jurkat"), required=True)
    command = commands.add_parser("fit")
    command.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.command == "resample":
        resample(args.h5ad, args.line)
    else:
        fit(args.workers)


if __name__ == "__main__":
    main()
