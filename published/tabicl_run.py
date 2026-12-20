#!/usr/bin/env python3
"""TabICL on the Nadig data: one fit for the correct anchors and one for each shuffle, and their losses.

  python published/tabicl_run.py fit --recipient hepg2 --fold 1 --anchors 32 --checkpoint CKPT --work WORK
  python published/tabicl_run.py losses --work WORK --out losses.csv

`fit` skips predictions that exist, so it can be restarted or split over jobs with --fits. `losses` writes
the unweighted squared error of each test perturbation, averaged over genes, for all folds with complete
predictions. The columns are those of results/published_methods/losses.csv.gz.
"""
import argparse
import csv
import json
import pickle
from pathlib import Path

import numpy as np

from tabicl_prepare import N_SHUFFLES, RECIPIENTS, SCREENS, Responses

FITS = ["correct"] + [f"shuffle_{m:03d}" for m in range(N_SHUFFLES)]


def tabicl(blocks, train_fraction, checkpoint, device):
    """The released model with the settings of its ten-block configuration."""
    from tfm_perturbation.models.transcriptomics.tabicl_multiview import TabICLMultiviewModel
    return TabICLMultiviewModel(
        control_label="control", batch_key="Batch", modality_pickle_paths={name: "in memory" for name in blocks},
        concat_modality_features=True, concat_impute_missing=True, presage_data_root=None, degs_cache_dir=None,
        x_decomposition="pca", x_pca_n_components=64, y_decomposition="pca", y_pca_n_components=128,
        cross_decomposition="none", scale_representation=True, scale_genes=False, fusion_weighting_mode="none",
        ica_r2_threshold=0.0, geometry_seed=42, train_selection="random", pct_train=train_fraction, pct_train_seed=42,
        tabicl_regressor={
            "n_estimators": 16, "norm_methods": "robust", "feat_shuffle_method": "none", "outlier_threshold": 3.5,
            "batch_size": None, "model_path": str(checkpoint), "allow_auto_download": False,
            "checkpoint_version": "tabicl-regressor-v2-20260212.ckpt", "random_state": 42, "use_amp": False,
            "use_fa3": False, "device": device})


def predict(features, anchors, y_anchor, split, train_fraction, checkpoint, device="cuda"):
    """Fit on the anchors and predict the test perturbations.

    y_anchor[s] is the response given to anchors[s]. The responses of all other perturbations are
    zeros, so the model has no access to them.
    """
    import torch
    labels = sorted(set().union(*features.values()) | set(anchors))
    index = {p: i for i, p in enumerate(labels)}
    responses = np.zeros((len(labels), y_anchor.shape[1]), dtype=np.float32)
    responses[[index[p] for p in anchors]] = y_anchor
    np.random.seed(42)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    table = tabicl(features, train_fraction, checkpoint, device)._fit_concatenated(features, split, index, responses)
    return table["test"]["perturbations"], np.asarray(table["test"]["mean_predictions"], dtype=np.float32)


def run_fits(args):
    folder = args.work / args.recipient
    fold = json.loads((folder / f"fold{args.fold}_{args.anchors}.json").read_text())
    with (folder / "features.pkl").open("rb") as f:
        features = pickle.load(f)
    y_anchor = Responses(args.work, args.recipient)[fold["anchors"]]
    out = folder / f"predictions_fold{args.fold}_{args.anchors}"
    out.mkdir(exist_ok=True)
    start, stop = (int(v) for v in args.fits.split(":"))
    for fit in FITS[start:stop]:
        if (out / f"{fit}.npy").exists():
            continue
        y = y_anchor if fit == "correct" else y_anchor[fold["shuffles"][int(fit[-3:])]]
        names, prediction = predict(features, fold["anchors"], y, fold["released_split"], fold["train_fraction"],
                                    args.checkpoint, args.device)
        assert names == fold["test"]
        np.save(out / f"{fit}.npy", prediction)
        print(out / fit, flush=True)


def panel_loss(prediction, truth, panels=None):
    """Mean squared error of each perturbation over all genes or over its own list of genes."""
    error2 = (np.asarray(prediction, dtype=float) - truth) ** 2
    if panels is None:
        return error2.mean(axis=1)
    return np.array([row[p].mean() if len(p) else np.nan for row, p in zip(error2, panels)])


def copy_predictions(source, anchors, y_anchor, test, target, mean):
    """Response of another screen, without and with the mean anchor difference added.

    Values that the screen does not have are filled with the mean of the anchor responses.
    """
    gene = {g: i for i, g in enumerate(source.genes)}
    shared = [i for i, g in enumerate(target.genes) if g in gene]
    columns = [gene[target.genes[i]] for i in shared]
    common = [i for i, p in enumerate(anchors) if p in source.index]
    rows = [i for i, p in enumerate(test) if p in source.index]
    copied = source[[test[i] for i in rows]][:, columns]
    out = {}
    for kind in ("copy", "shift"):
        values = copied
        if kind == "shift" and common:
            difference = y_anchor[common][:, shared] - source[[anchors[i] for i in common]][:, columns]
            values = copied + difference.mean(axis=0, dtype=float).astype(np.float32)
        out[kind] = np.tile(mean, (len(test), 1))
        if kind == "copy" or common:
            out[kind][np.ix_(rows, shared)] = values
    return out


def fold_losses(work, recipient, fold, budget, predictions, fits=FITS):
    """Rows of the loss table for one fold. predictions(fit) returns the predicted responses."""
    target = Responses(work, recipient)
    inputs = json.loads((work / recipient / f"fold{fold}_{budget}.json").read_text())
    test, anchors = inputs["test"], inputs["anchors"]
    truth, y_anchor = target[test].astype(float), target[anchors]
    mean = y_anchor.mean(axis=0, dtype=float).astype(np.float32)
    reference = {"no_change": np.zeros_like(truth), "mean": np.broadcast_to(mean, truth.shape)}
    for line in SCREENS:
        if line != recipient:
            source = Responses(work, line)
            for kind, values in copy_predictions(source, anchors, y_anchor, test, target, mean).items():
                reference[f"{kind}_{line}"] = values
    panels = {"all": None, **inputs["panels"]}
    other = next(line for line in RECIPIENTS if line != recipient)
    losses = {}
    for genes, p in panels.items():
        losses[genes] = {name: panel_loss(values, truth, p) for name, values in reference.items()}
        losses[genes]["copy"] = losses[genes][f"copy_{other}"]
        losses[genes]["shuffled"] = 0
    for fit in fits:
        prediction = predictions(fit)
        for genes, p in panels.items():
            value = panel_loss(prediction, truth, p)
            if fit == "correct":
                losses[genes]["model"] = value
            else:
                losses[genes]["shuffled"] = losses[genes]["shuffled"] + value / (len(fits) - 1)
    return [{"method": "tabicl", "dataset": "nadig", "destination": recipient, "source": other, "fold": fold,
             "anchors": len(anchors), "genes": genes, "loss": "unweighted", "perturbation": p,
             **{name: f"{value[i]:.8g}" for name, value in values.items()}}
            for genes, values in losses.items() for i, p in enumerate(test)
            if panels[genes] is None or panels[genes][i]]


def write_rows(path, rows):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)


def score(args):
    rows = []
    for recipient in RECIPIENTS:
        for budget in ("32", "quarter"):
            for fold in range(1, 6):
                folder = args.work / recipient / f"predictions_fold{fold}_{budget}"
                if all((folder / f"{fit}.npy").exists() for fit in FITS):
                    rows += fold_losses(args.work, recipient, fold, budget, lambda fit: np.load(folder / f"{fit}.npy"))
    write_rows(args.out, rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("fit")
    p.add_argument("--recipient", choices=RECIPIENTS, required=True)
    p.add_argument("--fold", type=int, choices=range(1, 6), required=True)
    p.add_argument("--anchors", choices=("32", "quarter"), required=True)
    p.add_argument("--fits", default=f"0:{len(FITS)}",
                   help="range of fits; 0 is the correct one, 1 to 128 the shuffles")
    p.add_argument("--checkpoint", type=Path, required=True, help="tabicl-regressor-v2-20260212.ckpt")
    p.add_argument("--device", default="cuda")
    p.add_argument("--work", type=Path, required=True)
    p.set_defaults(run=run_fits)
    p = commands.add_parser("losses")
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.set_defaults(run=score)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
