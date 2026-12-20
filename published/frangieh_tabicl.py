#!/usr/bin/env python3
"""TabICL from untreated to interferon-gamma-treated melanoma cells (Frangieh et al.).

  python published/frangieh_tabicl.py prepare --h5ad FrangiehIzar2021_RNA.h5ad --presage PRESAGE --work WORK
  python published/frangieh_tabicl.py fit --checkpoint CKPT --work WORK
  python published/frangieh_tabicl.py losses --work WORK --out losses.csv

The features are the responses of the untreated cells and the six gene priors of the Nadig experiments.
The model settings, the number of anchors (32) and the number of shuffles (128) are the same. `losses`
writes the unweighted squared error of each of the 178 test perturbations, averaged over all genes.
"""
import argparse
import json
import pickle
from pathlib import Path

import numpy as np

from tabicl_prepare import N_SHUFFLES, prior_blocks
from tabicl_run import FITS, panel_loss, predict, write_rows
from transfer_audit import shuffle

MIN_CELLS = 30


def single_guide_cells(obs):
    """Target of each cell with one detected guide, 'control' for guides without a genomic site, or None."""
    targets = []
    for moi, guide, detected in zip(obs.MOI, obs.sgRNA.astype(str), obs.guide_id.astype(str)):
        if moi != 1 or detected != guide or guide == "nan" or guide.startswith("ONE_NON-GENE_SITE_"):
            targets.append(None)
        else:
            targets.append("control" if guide.startswith("NO_SITE_") else guide.rsplit("_", 1)[0])
    return np.array(targets, dtype=object)


def mean_expression(x, cells, group, n_groups):
    """Mean over the cells of each group of log1p counts per million. x is stored by gene."""
    position = np.full(x.shape[0], -1)
    position[cells] = np.arange(len(cells))
    total = np.zeros(len(cells))
    sums = np.zeros((n_groups, x.shape[1]))
    for step in ("total", "sum"):
        for gene in range(x.shape[1]):
            part = slice(x.indptr[gene], x.indptr[gene + 1])
            row = position[x.indices[part]]
            count = x.data[part][row >= 0].astype(float)
            row = row[row >= 0]
            if step == "total":
                np.add.at(total, row, count)
            else:
                sums[:, gene] = np.bincount(group[row], np.log1p(count * (1e6 / total[row])), n_groups)
    return sums / np.bincount(group, minlength=n_groups)[:, None]


def prepare(args):
    import anndata as ad
    from scipy import sparse
    data = ad.read_h5ad(args.h5ad)
    target = single_guide_cells(data.obs)
    condition = data.obs.perturbation_2.astype(str).to_numpy()
    conditions = {"untreated": "Control", "ifng": "IFNγ"}
    enough = []
    for name in conditions.values():
        genes, n = np.unique([t for t in target[condition == name] if t is not None], return_counts=True)
        enough.append(set(genes[n >= MIN_CELLS]) - {"control"})
    priors = prior_blocks(args.presage / "cache", enough[0] & enough[1])
    perturbations = sorted(set().union(*priors.values()))
    anchors = sorted(str(g) for g in np.random.RandomState(42).choice(perturbations, 32, replace=False))
    test = [g for g in perturbations if g not in anchors]

    x = sparse.csc_matrix(data.X)
    index = {g: i for i, g in enumerate(perturbations + ["control"])}
    response = {}
    for name, label in conditions.items():
        cells = np.flatnonzero((condition == label) & np.isin(target, list(index)))
        mean = mean_expression(x, cells, np.array([index[g] for g in target[cells]]), len(index))
        response[name] = mean[:-1] - mean[-1]
    features = {**priors, "frangieh_untreated_RNA": dict(zip(perturbations, response["untreated"].astype(np.float32)))}
    maps = shuffle.derangements([np.arange(32)], N_SHUFFLES, np.random.RandomState(20261003))

    args.work.mkdir(parents=True, exist_ok=True)
    np.savez(args.work / "responses.npz", perturbations=perturbations,
             genes=np.array(data.var_names, dtype=str), **response)
    with (args.work / "features.pkl").open("wb") as f:
        pickle.dump(features, f, protocol=5)
    (args.work / "assignment.json").write_text(
        json.dumps({"anchors": anchors, "test": test, "shuffles": maps.tolist()}))


def load(work):
    data = np.load(work / "responses.npz")
    fold = json.loads((work / "assignment.json").read_text())
    index = {g: i for i, g in enumerate(data["perturbations"].tolist())}
    anchors, test = ([index[g] for g in fold[k]] for k in ("anchors", "test"))
    return fold, data["untreated"], data["ifng"], anchors, test


def fit(args):
    fold, _, response, anchors, _ = load(args.work)
    with (args.work / "features.pkl").open("rb") as f:
        features = pickle.load(f)
    y_anchor = response[anchors].astype(np.float32)
    split = {"train": fold["anchors"], "val": [], "test": fold["test"]}
    out = args.work / "predictions"
    out.mkdir(exist_ok=True)
    start, stop = (int(v) for v in args.fits.split(":"))
    for name in FITS[start:stop]:
        if (out / f"{name}.npy").exists():
            continue
        y = y_anchor if name == "correct" else y_anchor[fold["shuffles"][int(name[-3:])]]
        names, prediction = predict(features, fold["anchors"], y, split, 1.0, args.checkpoint, args.device)
        assert names == fold["test"]
        np.save(out / f"{name}.npy", prediction)
        print(out / name, flush=True)


def loss_rows(work, predictions):
    fold, source, response, anchors, test = load(work)
    truth = response[test]
    losses = {"no_change": panel_loss(np.zeros_like(truth), truth),
              "mean": panel_loss(np.broadcast_to(response[anchors].mean(axis=0), truth.shape), truth),
              "copy": panel_loss(source[test], truth), "model": panel_loss(predictions("correct"), truth),
              "shuffled": np.mean([panel_loss(predictions(name), truth) for name in FITS[1:]], axis=0)}
    return [{"method": "tabicl", "dataset": "frangieh", "destination": "ifng", "source": "untreated", "fold": 1,
             "anchors": 32, "genes": "all", "loss": "unweighted", "perturbation": p,
             **{name: f"{value[i]:.8g}" for name, value in losses.items()}} for i, p in enumerate(fold["test"])]


def score(args):
    write_rows(args.out, loss_rows(args.work, lambda name: np.load(args.work / "predictions" / f"{name}.npy")))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("prepare")
    p.add_argument("--h5ad", type=Path, required=True)
    p.add_argument("--presage", type=Path, required=True, help="PRESAGE code with its data archive unpacked")
    p.add_argument("--work", type=Path, required=True)
    p.set_defaults(run=prepare)
    p = commands.add_parser("fit")
    p.add_argument("--checkpoint", type=Path, required=True, help="tabicl-regressor-v2-20260212.ckpt")
    p.add_argument("--fits", default=f"0:{len(FITS)}",
                   help="range of fits; 0 is the correct one, 1 to 128 the shuffles")
    p.add_argument("--device", default="cuda")
    p.add_argument("--work", type=Path, required=True)
    p.set_defaults(run=fit)
    p = commands.add_parser("losses")
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.set_defaults(run=score)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
