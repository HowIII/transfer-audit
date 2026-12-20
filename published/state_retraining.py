#!/usr/bin/env python3
"""Retraining of STATE on one fold of the Replogle data, with correct and with shuffled anchors.

STATE is trained on all perturbations of the source line and the cells of the 32 anchors in the new
line. A shuffle renames the anchor labels of the cells in the new line; the cells themselves do not
change. The fold, the anchors and the first ten stratified shuffles are those of the ridge adapters.

  split     write the cells of K562 and RPE1 from replogle_concat.h5ad to one file per line
  prepare   write the relabeled .h5ad views and the STATE data configurations
  train     train one run and predict the held-out perturbations (needs the `state` package and a GPU)
  score     losses per perturbation for all finished runs

--cells is the directory with k562.h5ad and rpe1.h5ad written by `split`.
"""
import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "experiments")]
from crispri_ridge import anchors_for, fold_assignment, maps_for  # noqa: E402
from transfer_audit import data, losses  # noqa: E402

FOLD, K, N_SHUFFLES = 0, 32, 10
DIRECTIONS = data.DIRECTIONS["replogle"]
RUNS = ["correct"] + [f"shuffle_{i:02d}" for i in range(N_SHUFFLES)]
SETTINGS = """data.kwargs.embed_key=X_state data.kwargs.output_space=gene data.kwargs.basal_mapping_strategy=random
data.kwargs.num_workers=4 data.kwargs.batch_col=gem_group data.kwargs.pert_col=audit_gene
data.kwargs.cell_type_key=cell_line data.kwargs.control_pert=non-targeting model=state
model.kwargs.cell_set_len=64 model.kwargs.hidden_dim=328 model.kwargs.n_encoder_layers=1
model.kwargs.n_decoder_layers=1 model.kwargs.batch_encoder=true training.max_steps=100000
training.batch_size=64 training.lr=0.001 training.train_seed=42 training.val_freq=2000
training.gradient_clip_val=10 wandb=default use_wandb=false""".split()


# The `state` command without the validation batches that Lightning runs before training.
STATE_TRAIN = """
import functools
import lightning.pytorch as pl
pl.Trainer = functools.partial(pl.Trainer, num_sanity_val_steps=0)
from state.__main__ import main
main()
"""


def split(args):
    import anndata as ad
    cells = ad.read_h5ad(args.concat, backed="r")
    args.cells.mkdir(parents=True, exist_ok=True)
    for line in ("k562", "rpe1"):
        cells[(cells.obs["cell_line"] == line).to_numpy()].to_memory().write_h5ad(args.cells / f"{line}.h5ad")
        print("wrote", args.cells / f"{line}.h5ad")


def assignment(source, destination):
    """Names of the anchors, of the validation and held-out perturbations, and the shuffles."""
    names = np.array(data.perturbations("replogle"))
    folds = fold_assignment()["replogle"]
    anchors = anchors_for("replogle", np.flatnonzero(folds != FOLD), FOLD, K)
    x = data.crispri("replogle", source, destination)["x"]
    maps = maps_for(x[anchors], "replogle", source, destination, FOLD, K)["stratified"][:N_SHUFFLES]
    validation = [n for n in names[folds == FOLD + 1] if n not in set(names[anchors])]
    return list(names[anchors]), validation, list(names[folds == FOLD]), maps


def text(values):
    return np.array([v.decode() if isinstance(v, bytes) else str(v) for v in values])


def write_view(source_file, view_file, new_label=None):
    """Copy of the cell metadata with a label column `audit_gene`; expression is linked, not copied."""
    view_file.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(source_file, "r") as source, h5py.File(view_file, "w") as view:
        view.attrs.update(source.attrs)
        source.copy("obs", view, name="obs")
        for key in set(source) - {"obs"}:
            view[key] = h5py.ExternalLink(str(source_file.resolve()), f"/{key}")
        obs = view["obs"]
        obs.copy("gene", obs, name="audit_gene")
        obs.attrs["column-order"] = np.array([*text(obs.attrs["column-order"]), "audit_gene"],
                                             dtype=h5py.string_dtype("utf-8"))
        if new_label:
            names = {n: i for i, n in enumerate(text(obs["audit_gene/categories"][:]))}
            old = obs["audit_gene/codes"][:]
            new = old.copy()
            for before, after in new_label.items():
                new[old == names[before]] = names[after]
            obs["audit_gene/codes"][:] = new


def prepare(args):
    for source, destination in DIRECTIONS:
        anchors, validation, _, maps = assignment(source, destination)
        with h5py.File(args.cells / f"{destination}.h5ad") as f:
            labels = text(f["obs/gene/categories"][:])
        test = [n for n in labels if n not in {"non-targeting", *anchors, *validation}]
        for run, shuffle in zip(RUNS, [None, *maps]):
            folder = args.out / f"{source}_to_{destination}" / run
            write_view(args.cells / f"{source}.h5ad", folder / "cells" / f"{source}.h5ad")
            # Anchor i is trained on the cells of anchor shuffle[i].
            names = None if shuffle is None else {anchors[j]: anchors[i] for i, j in enumerate(shuffle)}
            write_view(args.cells / f"{destination}.h5ad", folder / "cells" / f"{destination}.h5ad", names)
            (folder / "data.toml").write_text(
                f"[datasets]\nreplogle = {json.dumps(str((folder / 'cells').resolve()))}\n\n"
                f"[training]\nreplogle = \"train\"\n\n[zeroshot]\n\n[fewshot]\n[fewshot.\"replogle.{destination}\"]\n"
                f"val = {json.dumps(validation)}\ntest = {json.dumps(test)}\n")


def train(args):
    folder = (args.out / args.direction / args.run).resolve()
    subprocess.run([sys.executable, "-c", STATE_TRAIN, "tx", "train", f"data.kwargs.toml_config_path={folder / 'data.toml'}", *SETTINGS,
                    f"output_dir={folder}", "name=model"], check=True)
    subprocess.run(["state", "tx", "predict", "--output-dir", str(folder / "model"), "--checkpoint", "best.ckpt",
                    "--profile", "de", "--predict-only"], check=True)


def mean_responses(prediction, observed, cells, names):
    """Mean predicted and observed response of each perturbation, relative to the control cell STATE drew."""
    with h5py.File(prediction) as p, h5py.File(observed) as o, h5py.File(cells) as c:
        obs = p["obs"]
        column = {k: text(obs[k]["categories"][:])[obs[k]["codes"][:]] if isinstance(obs[k], h5py.Group) else text(obs[k][:])
                  for k in ("audit_gene", "ctrl_cell_barcode")}
        controls = c["obsm/X_hvg"][:]
        out = []
        for name in names:
            rows = np.flatnonzero(column["audit_gene"] == name)
            control = controls[[int(b.rsplit("_", 1)[-1]) for b in column["ctrl_cell_barcode"][rows]]].astype(float)
            out.append([(f["X"][rows].astype(float) - control).mean(axis=0) for f in (p, o)])
    return np.array(out).transpose(1, 0, 2)


def score(args):
    rows = []
    for source, destination in DIRECTIONS:
        direction = f"{source}_to_{destination}"
        anchors, _, held_out, _ = assignment(source, destination)
        d = data.crispri("replogle", source, destination)
        index = {n: i for i, n in enumerate(d["names"])}
        cells = args.cells / f"{destination}.h5ad"
        with h5py.File(cells) as f:
            genes = text(f["var/gene_name_index"][:])[f["var/highly_variable"][:].astype(bool)]
        column = {n: i for i, n in enumerate(d["genes"])}
        use = [column[n] for n in genes]
        evaluation = [index[n] for n in held_out]
        weights = losses.inverse_variance_weights(np.delete(d["x"], evaluation, axis=0))[use]
        mean = (0.5 * (d["y"][0] + d["y"][1]))[[index[n] for n in anchors]].mean(axis=0)[use]
        x = d["x"][evaluation][:, use]
        position = {n: i for i, n in enumerate(genes)}
        own = np.array([position.get(n, -1) for n in held_out])

        predictions, truth = {}, None
        for run in RUNS:
            folder = args.out / direction / run / "model" / "eval_best.ckpt"
            if (folder / "adata_pred.h5ad").exists():
                predictions[run], truth = mean_responses(folder / "adata_pred.h5ad", folder / "adata_real.h5ad", cells, held_out)
        print(direction, "finished runs:", len(predictions))
        for name, w in (("weighted", weights), ("unweighted", np.ones_like(weights))):
            def loss(prediction):
                error = (prediction - truth) ** 2 * w
                return error.sum(axis=1) - np.where(own >= 0, error[np.arange(len(own)), own], 0)
            shuffled = [loss(p) for run, p in predictions.items() if run != "correct"]
            values = {"no_change": loss(0), "mean": loss(mean), "copy": loss(x), "model": loss(predictions["correct"])}
            if shuffled:
                values["shuffled"] = np.mean(shuffled, axis=0)
            rows += [{"source": source, "destination": destination, "loss": name, "perturbation": n,
                      **{k: f"{v[i]:.8g}" for k, v in values.items()}} for i, n in enumerate(held_out)]
    with (args.out / "losses.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("split", "prepare", "train", "score"))
    parser.add_argument("--cells", type=Path, help="directory with k562.h5ad and rpe1.h5ad")
    parser.add_argument("--concat", type=Path, help="replogle_concat.h5ad, for split")
    parser.add_argument("--out", type=Path, default=Path("work/state"))
    parser.add_argument("--direction", choices=[f"{s}_to_{d}" for s, d in DIRECTIONS])
    parser.add_argument("--run", choices=RUNS)
    args = parser.parse_args()
    {"split": split, "prepare": prepare, "train": train, "score": score}[args.command](args)


if __name__ == "__main__":
    main()
