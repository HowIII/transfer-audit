#!/usr/bin/env python3
"""PRESAGE on the Nadig data with 32 anchors and 29 cells per anchor.

  python published/presage_run.py assign --cells CELLS --out presage.npz
  python published/presage_run.py fit --cells CELLS --presage PRESAGE --destination jurkat --fold 1 \\
      --arm correct --work WORK
  python published/presage_run.py losses --cells CELLS --work WORK --out losses.csv

`assign` selects the cells of the anchors and draws 64 permutations of their perturbation labels within
each batch; its output is in published/assignments/presage.npz. `fit` trains one model, with --arm correct
or with the number of a permutation from 0 to 63, and predicts the test perturbations. Each fit needs its
own process, because PRESAGE stores embeddings derived from the training data in its working directory.
`losses` writes the squared error of each test perturbation, summed over the genes except the perturbed
one, for all folds with complete predictions. CELLS is the file replogle_concat.h5ad (see data/README.md).
"""
import argparse
import hashlib
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "experiments")]
from crispri_ridge import anchors_for, fold_assignment  # noqa: E402
from transfer_audit import data  # noqa: E402
from transfer_audit.losses import inverse_variance_weights  # noqa: E402

OTHER = {"hepg2": "jurkat", "jurkat": "hepg2"}
ASSIGNMENTS = REPO / "published" / "assignments" / "presage.npz"
N_GENES, N_CELLS, N_SHUFFLES = 2000, 29, 64
ARMS = ["correct"] + [str(m) for m in range(N_SHUFFLES)]
# Strings that seed the cell selection and the permutations.
CELLS_SEED = "nadig_native_state_equal30_v1"
DROP_SEED = "nadig_native_state_within_gem_equal29_v1"
SHUFFLE_SEED = "nadig_native_state_within_gem_uniform_matching_v2"


def generator(text):
    return np.random.Generator(np.random.PCG64(int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "big")))


class Cells:
    """Cells of one line: perturbation, batch, and log-normalized values of 2,000 variable genes.

    Cells are numbered from the first cell of the line, whose cells are contiguous in the file.
    """

    def __init__(self, path, line):
        import h5py
        from anndata.io import read_elem
        self.path = path
        with h5py.File(path, "r") as f:
            rows = np.flatnonzero(np.asarray(read_elem(f["obs/cell_line"])).astype(str) == line)
            self.start, self.stop = int(rows[0]), int(rows[-1]) + 1
            assert self.stop - self.start == len(rows)
            self.perturbation = np.asarray(read_elem(f["obs/gene"])).astype(str)[self.start:self.stop]
            self.batch = f["obs/gem_group"][self.start:self.stop]
            variable = np.asarray(f["var/highly_variable"], dtype=bool)
            self.genes = np.asarray(read_elem(f["var/gene_name_index"])).astype(str)[variable].tolist()

    def rows(self, perturbation):
        return np.flatnonzero(self.perturbation == perturbation)

    def values(self):
        import h5py
        with h5py.File(self.path, "r") as f:
            return f["obsm/X_hvg"][self.start:self.stop]


def fold_perturbations(fold):
    """Anchors and test perturbations. Folds and anchors are those of the CRISPRi ridge experiments."""
    names, folds = np.array(data.perturbations("nadig")), fold_assignment()["nadig"]
    anchors = anchors_for("nadig", np.flatnonzero(folds != fold - 1), fold - 1, 32)
    return names[anchors].tolist(), names[folds == fold - 1].tolist()


def fit_and_validation(anchors):
    """28 anchors to fit the weights and 4 anchors for early stopping."""
    validation = sorted(anchors, key=lambda g: hashlib.sha256(f"presage-validation-v1|42|{g}".encode()).hexdigest())[:4]
    return [g for g in anchors if g not in validation], validation


def select_cells(line, anchors, cells):
    """29 cells per anchor, such that the labels can be permuted within batches.

    30 cells are drawn per anchor and one is dropped. A permutation that gives every cell the label of
    another anchor exists if no anchor has more than half of the selected cells of a batch.
    """
    drawn = {g: np.sort(generator(f"{CELLS_SEED}\0{line}\0{g}").choice(cells.rows(g), N_CELLS + 1, replace=False))
             for g in anchors}
    count = defaultdict(Counter)
    for g, rows in drawn.items():
        for batch, n in Counter(cells.batch[rows].tolist()).items():
            count[batch][g] = n

    def excess(batch):
        return 2 * max(count[batch].values()) - sum(count[batch].values())

    def key(g, row):
        return hashlib.sha256(f"{DROP_SEED}\0{line}\0{g}\0{row}".encode()).hexdigest()

    dropped = {}
    for batch in [b for b in count if excess(b) > 0]:
        g = max(count[batch], key=lambda a: (count[batch][a], a))
        dropped[g] = min((r for r in drawn[g] if cells.batch[r] == batch), key=lambda r: key(g, r))
    for g, row in dropped.items():
        count[cells.batch[row]][g] -= 1
    for g in sorted(set(anchors) - set(dropped)):
        # Cells of the largest batches first.
        for row in sorted(drawn[g], key=lambda r: (-sum(count[cells.batch[r]].values()), key(g, r))):
            count[cells.batch[row]][g] -= 1
            if excess(cells.batch[row]) <= 0:
                dropped[g] = row
                break
            count[cells.batch[row]][g] += 1
    assert set(dropped) == set(anchors) and all(excess(batch) <= 0 for batch in count)
    return np.sort(np.concatenate([rows[rows != dropped[g]] for g, rows in drawn.items()]))


def permute_within_batches(line, fold, rows, cells):
    """shuffles[m, i] is the selected cell whose expression is given to selected cell i."""
    # The first fold was run before the others and its seeds do not contain the fold.
    prefix = SHUFFLE_SEED + (f"\0presage_fold_extension_20261003_v1\0fold{fold - 1}" if fold > 1 else "")
    shuffles = np.empty((N_SHUFFLES, len(rows)), dtype=np.int16)
    for m in range(N_SHUFFLES):
        for batch in np.unique(cells.batch[rows]):
            members = np.flatnonzero(cells.batch[rows] == batch)
            label = cells.perturbation[rows[members]]
            rng = generator(f"{prefix}\0{line}\0{m}\0{batch}")
            while True:
                order = rng.permutation(len(members))
                if np.all(label != label[order]):
                    break
            shuffles[m, members] = members[order]
    return shuffles


def assign(args):
    out = {}
    for line in OTHER:
        cells = Cells(args.cells, line)
        for fold in range(1, 6):
            anchors, test = fold_perturbations(fold)
            rows = select_cells(line, anchors, cells)
            out[f"fold{fold}_anchors"], out[f"fold{fold}_test"] = np.array(anchors), np.array(test)
            out[f"fold{fold}_validation"] = np.array(fit_and_validation(anchors)[1])
            out[f"fold{fold}_{line}_cells"] = rows.astype(np.int32)
            out[f"fold{fold}_{line}_shuffles"] = permute_within_batches(line, fold, rows, cells)
    np.savez_compressed(args.out, **out)


def control_mean(values):
    return sum(np.asarray(values[i:i + 512], dtype=float).sum(axis=0) for i in range(0, len(values), 512)) / len(values)


def training_cells(cells, anchors, test, rows, order):
    """Anchor and control cells of the destination, and the mean of the control cells.

    The model needs a gene for each perturbation; genes that are not among the 2,000 get the value zero.
    """
    import anndata as ad
    import pandas as pd
    every = np.union1d(rows, cells.rows("non-targeting"))
    is_anchor = np.isin(every, rows)
    x = cells.values()[every]
    control = control_mean(x[~is_anchor])
    if order is not None:
        x[is_anchor] = x[is_anchor][order]
    extra = [g for g in dict.fromkeys(anchors + test) if g not in set(cells.genes)]
    genes = cells.genes + extra
    label = np.where(is_anchor, cells.perturbation[every], "control")
    obs = pd.DataFrame({"perturbation": label, "gene": label}, index=[str(r) for r in every])
    var = pd.DataFrame({"gene_name": genes, "measured_gene": [True] * N_GENES + [False] * len(extra)}, index=genes)
    x = np.concatenate([x, np.zeros((len(x), len(extra)), dtype=np.float32)], axis=1)
    return ad.AnnData(X=x, obs=obs, var=var), control


def model_settings(presage, destination, work):
    """Released defaults with the settings released for the source line and the 40 released priors."""
    settings = json.loads((presage / "configs" / "defaults_config.json").read_text())
    for name in ("singles", f"nadig_{OTHER[destination]}"):
        update = json.loads((presage / "configs" / f"{name}_config.json").read_text())
        settings.update({k.replace("_", ".", 1): v for k, v in update.items()})
    model = {k.split(".", 1)[1]: v for k, v in settings.items() if k.startswith("model.")}
    listed = presage / "sample_files" / "prior_files" / "sample.knowledge_experimental.txt"
    priors = [str((presage / "src" / p).resolve()) for p in listed.read_text().split()]
    (work / "priors.txt").write_text("\n".join(priors) + "\n")
    model.update(pathway_files=str(work / "priors.txt"), pca_dim=None, learnable_gene_embedding=False,
                 source="anchors", dataset=f"nadig_{destination}")
    return model


def data_module(cells, anchors, test, destination, work):
    """Data module of PRESAGE that returns the given cells and uses 28 anchors to fit and 4 to validate."""
    from datamodule import compute_pseudobulk
    from presage_datamodule import ReploglePRESAGEDataModule

    class AnchorData(ReploglePRESAGEDataModule):
        def prepare_data(self):
            self._data_prepared = True

        def load_preprocessed(self):
            adata = cells.copy()
            self.n_genes, self.var_names, self.seed = adata.n_vars, adata.var_names, "anchors"
            self.degs = {g: [] for g in anchors + test}
            self.gs_file = self.pclust_file = self.ncells_per_perturbation_file = "None"
            self.pseudobulk = compute_pseudobulk(adata, self.perturb_field)
            self.centered_pseudobulk = self.pseudobulk - self.pseudobulk.loc["control"]
            return adata

    module = AnchorData(dataset=f"nadig_{destination}", batch_size=16, nperturb_clusters="None", use_pseudobulk=True,
                        preprocessing_zscore=False, data_dir=str(work / "data"))
    train, validation = fit_and_validation(anchors)
    (work / "split.json").write_text(json.dumps({"train": train, "val": validation, "test": []}))
    module.split_path = str(work / "split.json")
    module.do_test_eval = False
    return module


def fit(args):
    presage, folder = args.presage.resolve(), args.work.resolve() / f"{args.destination}_fold{args.fold}"
    assignments = np.load(args.assignments)
    anchors, test = (assignments[f"fold{args.fold}_{k}"].tolist() for k in ("anchors", "test"))
    key = f"fold{args.fold}_{args.destination}"
    order = None if args.arm == "correct" else assignments[f"{key}_shuffles"][int(args.arm)].astype(int)
    cells, control = training_cells(Cells(args.cells, args.destination), anchors, test,
                                    assignments[f"{key}_cells"], order)
    work = folder / args.arm
    work.mkdir(parents=True)
    os.chdir(work)
    sys.path.insert(0, str(presage / "src"))

    import pytorch_lightning as pl
    import torch
    from model_harness import ModelHarness
    from presage import PRESAGE
    from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint
    pl.seed_everything(42, workers=True)
    module = data_module(cells, anchors, test, args.destination, work)
    module.prepare_data()
    module.setup("fit")
    settings = model_settings(presage, args.destination, work)
    harness = ModelHarness(PRESAGE(dict(settings), module, module.pert_covariates.shape[1], module.n_genes),
                           module, dict(settings))
    best = ModelCheckpoint(monitor="val_loss", dirpath=str(work / "checkpoints"), save_top_k=1, mode="min")
    trainer = pl.Trainer(
        accelerator=args.device, devices=1, precision="32", max_epochs=args.max_epochs, logger=False,
        enable_progress_bar=False, num_sanity_val_steps=10, reload_dataloaders_every_n_epochs=1, gradient_clip_val=0.1,
        callbacks=[EarlyStopping(monitor="val_loss", min_delta=1e-6, patience=10, mode="min"), best])
    trainer.fit(harness, datamodule=module)

    state = torch.load(best.best_model_path, map_location="cpu", weights_only=False)["state_dict"]
    harness.load_state_dict(state)
    device = "cuda" if args.device == "gpu" else args.device
    harness.to(device).eval()
    position = {g: i for i, g in enumerate(cells.var_names)}
    perturbed = torch.zeros((len(test), cells.n_vars), device=device)
    perturbed[range(len(test)), [position[g] for g in test]] = 1
    with torch.inference_mode():
        prediction = torch.cat([harness(p, torch.empty((len(p), 0), device=device))[0] for p in perturbed.split(16)])
    # PRESAGE predicts changes from its own float32 control mean.
    offset = np.asarray(module.train_dataset.control_mean.iloc[0], dtype=float)[:N_GENES] - control
    np.save(folder / f"{args.arm}.npy", prediction.cpu().numpy().astype(float)[:, :N_GENES] + offset)


def mean_responses(cells, values, groups):
    """Mean of each group of cells minus the mean of the control cells."""
    control = control_mean(values[cells.rows("non-targeting")])
    return np.stack([values[rows].astype(float).mean(axis=0) for rows in groups]) - control


def fold_losses(cells, values, destination, fold, assignments, predictions):
    """Rows of the loss table for one fold. predictions(arm) returns the predicted responses."""
    source = OTHER[destination]
    here, there = cells[destination], cells[source]
    anchors, test = (assignments[f"fold{fold}_{k}"].tolist() for k in ("anchors", "test"))
    selected = assignments[f"fold{fold}_{destination}_cells"]
    truth = mean_responses(here, values[destination], [here.rows(g) for g in test])
    y_anchor = mean_responses(here, values[destination], [selected[here.perturbation[selected] == g] for g in anchors])
    copied = mean_responses(there, values[source], [there.rows(g) for g in test])

    # Gene weights use the source responses outside the test fold and the next fold, plus the anchors.
    names, folds = np.array(data.perturbations("nadig")), fold_assignment()["nadig"]
    left_out = set(names[(folds == fold - 1) | (folds == fold % 5)]) - set(anchors) | {"non-targeting"}
    weight_names = [g for g in np.unique(there.perturbation) if g not in left_out]
    weights = inverse_variance_weights(mean_responses(there, values[source], [there.rows(g) for g in weight_names]))

    gene = {g: i for i, g in enumerate(here.genes)}
    rows = []
    for name, w in (("unweighted", np.ones(N_GENES)), ("weighted", weights)):
        def total(prediction):
            error2 = (prediction - truth) ** 2 * w
            for i, g in enumerate(test):
                if g in gene:
                    error2[i, gene[g]] = 0
            return error2.sum(axis=1)

        losses = {"mean": total(y_anchor.mean(axis=0)), "copy": total(copied), "model": total(predictions("correct")),
                  "shuffled": np.mean([total(predictions(arm)) for arm in ARMS[1:]], axis=0)}
        rows += [{"method": "presage", "dataset": "nadig", "destination": destination, "source": source, "fold": fold,
                  "anchors": len(anchors), "genes": "all", "loss": name, "perturbation": g,
                  **{k: f"{v[i]:.8g}" for k, v in losses.items()}} for i, g in enumerate(test)]
    return rows


def score(args):
    from tabicl_run import write_rows
    assignments = np.load(args.assignments)
    cells = {line: Cells(args.cells, line) for line in OTHER}
    values = {line: cells[line].values() for line in OTHER}
    rows = []
    for destination in OTHER:
        for fold in range(1, 6):
            folder = args.work / f"{destination}_fold{fold}"
            if all((folder / f"{arm}.npy").exists() for arm in ARMS):
                rows += fold_losses(cells, values, destination, fold, assignments,
                                    lambda arm: np.load(folder / f"{arm}.npy"))
    write_rows(args.out, rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("assign")
    p.add_argument("--cells", type=Path, required=True, help="replogle_concat.h5ad")
    p.add_argument("--out", type=Path, required=True)
    p.set_defaults(run=assign)
    p = commands.add_parser("fit")
    p.add_argument("--cells", type=Path, required=True, help="replogle_concat.h5ad")
    p.add_argument("--presage", type=Path, required=True, help="PRESAGE code with its data archive unpacked")
    p.add_argument("--assignments", type=Path, default=ASSIGNMENTS)
    p.add_argument("--destination", choices=OTHER, required=True)
    p.add_argument("--fold", type=int, choices=range(1, 6), required=True)
    p.add_argument("--arm", choices=ARMS, required=True, metavar="ARM")
    p.add_argument("--device", default="gpu", choices=("gpu", "cpu"))
    p.add_argument("--max-epochs", type=int, default=1000)
    p.add_argument("--work", type=Path, required=True)
    p.set_defaults(run=fit)
    p = commands.add_parser("losses")
    p.add_argument("--cells", type=Path, required=True, help="replogle_concat.h5ad")
    p.add_argument("--assignments", type=Path, default=ASSIGNMENTS)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.set_defaults(run=score)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
