#!/usr/bin/env python3
"""Inputs of the TabICL workflow on the Nadig data.

  python published/tabicl_prepare.py responses --line hepg2 --raw RAW --work WORK   once for each of the five screens
  python published/tabicl_prepare.py inputs --recipient hepg2 --presage PRESAGE --work WORK   once for hepg2 and jurkat

`responses` normalizes each cell to 10,000 counts, applies log1p and writes the mean response of every
perturbation (layer "mean"). For HepG2 and Jurkat it also ranks the genes of each perturbation for the
20 DE genes. `inputs` writes the ten feature blocks and, for each released split, the anchors, the test
perturbations and the shuffles. PRESAGE is a copy of the PRESAGE code with its data archive unpacked; it
holds the gene priors (cache/) and the splits (splits/).
"""
import argparse
import gzip
import json
import pickle
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from transfer_audit import shuffle  # noqa: E402

RECIPIENTS = ("hepg2", "jurkat")
RAW = {"hepg2": "GSE264667_hepg2_raw_singlecell_01.h5ad",
       "jurkat": "GSE264667_jurkat_raw_singlecell_01.h5ad",
       "k562_essential": "ReplogleWeissman2022_K562_essential.h5ad",
       "k562_genome_wide": "ReplogleWeissman2022_K562_gwps.h5ad",
       "rpe1": "ReplogleWeissman2022_rpe1.h5ad"}
# Block names of the released configuration. The model concatenates the blocks in alphabetical order.
SCREENS = {"hepg2": "perturbseq_hepg2", "jurkat": "perturbseq_jurkat", "k562_genome_wide": "perturbseq_k562_gw",
           "k562_essential": "perturbseq_k562_essential", "rpe1": "perturbseq_rpe1_essential"}
PRIORS = {"funk_cellprofiler": "other_embeddings/funk.cellprofiler.embeddings.pkl",
          "biogpt_gene2biogpt": "other_embeddings/biogpt_emb_gene2biogpt.pkl",
          "esm_gene2esm": "other_embeddings/esm_emb_gene2esm.pkl",
          "crispr_gene_effect_depmap": "other_embeddings/CRISPRGeneEffectDepMap.pkl",
          "stringdb_human_medium": "pathway_embeddings/stringdb.human.medium.pkl",
          "stringdb_human_highest": "pathway_embeddings/stringdb.human.highest.pkl"}
N_SHUFFLES = 128
SHUFFLE_SEED = {"32": 2026103300, "quarter": 2026100200}  # plus 10 for Jurkat, plus the index of the split


def normalize(x):
    """Counts of each cell scaled to 10,000 and log1p-transformed."""
    import anndata as ad
    import scanpy as sc
    from scipy import sparse
    cells = ad.AnnData(X=np.asarray(x.toarray() if sparse.issparse(x) else x))
    sc.pp.normalize_total(cells, target_sum=1e4)
    sc.pp.log1p(cells)
    return cells.X


def normalized(matrix, rows, columns, chunk):
    """Normalized values of some cells, read in chunks. All genes enter the cell totals."""
    out = np.empty((len(rows), len(columns)), dtype=np.float32)
    for start in range(0, len(rows), chunk):
        part = rows[start:start + chunk]
        out[start:start + len(part)] = normalize(matrix[part, :])[:, columns]
    return out


def nadig_cells(path, chunk):
    """Normalized cells with the 5,000 most variable genes of the control cells and all perturbed genes."""
    import anndata as ad
    import pandas as pd
    import scanpy as sc
    raw = ad.read_h5ad(path, backed="r")
    obs, var = raw.obs.copy(), raw.var.copy()
    symbols = var.gene_name.astype(str)
    copies = Counter(symbols)
    var.index = pd.Index([f"{g}_{i}" if copies[g] > 1 else g for i, g in zip(var.index, symbols)])
    obs["perturbation"] = obs.gene.astype(str).replace({"non-targeting": "control"})
    everything = np.arange(raw.n_vars)
    controls = ad.AnnData(X=normalized(raw.X, np.flatnonzero(obs.perturbation == "control"), everything, chunk),
                          var=var.copy())
    sc.pp.highly_variable_genes(controls, n_top_genes=5000)
    columns = np.flatnonzero(controls.var.highly_variable | var.index.isin(obs.perturbation.unique()))
    size = obs.perturbation.value_counts()
    rows = np.flatnonzero(obs.perturbation.isin(size[size >= 10].index))
    return ad.AnnData(X=normalized(raw.X, rows, columns, chunk), obs=obs.iloc[rows].copy(),
                      var=var.iloc[columns].copy())


def replogle_means(path, chunk):
    """Mean normalized expression of each perturbation over all genes of a Replogle screen."""
    import anndata as ad
    import pandas as pd
    raw = ad.read_h5ad(path, backed="r")
    names, code = np.unique(raw.obs.perturbation.astype(str).to_numpy(), return_inverse=True)
    total = np.zeros((len(names), raw.n_vars))
    for start in range(0, raw.n_obs, chunk):
        values = normalize(raw.X[start:start + chunk, :])
        np.add.at(total, code[start:start + len(values)], values)
    return ad.AnnData(X=total / np.bincount(code)[:, None], obs=pd.DataFrame({"perturbation": names}, index=names),
                      var=raw.var.copy())


def build_responses(args):
    from tfm_perturbation.evaluation.presage_degs import compute_or_load_presage_degs
    from tfm_perturbation.models.transcriptomics.tabicl_multiview import _build_rna_logfc_adata
    path = args.raw / RAW[args.line]
    folder = args.work / args.line
    folder.mkdir(parents=True, exist_ok=True)
    cells = (nadig_cells if args.line in RECIPIENTS else replogle_means)(path, args.chunk)
    # Mean of each perturbation minus the mean of all control cells. The files have no "Batch" column.
    _build_rna_logfc_adata(cells, "perturbation", "Batch", "control").write_h5ad(folder / "rna_logfc.h5ad")
    if args.line in RECIPIENTS:
        compute_or_load_presage_degs(cells, "perturbation", "control", folder / "degs", top_n_genes=2000)


class Responses:
    """Responses of one screen: labels, gene names and symbols, and rows of the matrix."""

    def __init__(self, work, line):
        import anndata as ad
        import h5py
        from tfm_perturbation.utils import normalize_perturbation_label
        self.path = Path(work) / line / "rna_logfc.h5ad"
        with h5py.File(self.path, "r") as f:
            obs, var = ad.io.read_elem(f["obs"]), ad.io.read_elem(f["var"])
        self.labels = [normalize_perturbation_label(str(p), "control") for p in obs.perturbation]
        self.index = {p: i for i, p in enumerate(self.labels)}
        self.genes = list(var.index.astype(str))
        self.symbols = list(var.gene_name.astype(str)) if "gene_name" in var else self.genes

    def __getitem__(self, perturbations):
        import h5py
        rows = np.array([self.index[p] for p in perturbations])
        order = np.argsort(rows)
        with h5py.File(self.path, "r") as f:
            values = np.asarray(f["layers/mean"][rows[order], :], dtype=np.float32)
        return values[np.argsort(order)]


def prior_blocks(cache, perturbations):
    """The six gene priors, restricted to the given perturbations."""
    from tfm_perturbation.models.transcriptomics.tabicl_multiview import _build_pickle_modality_table
    tables = {name: _build_pickle_modality_table(cache / file, "control") for name, file in PRIORS.items()}
    keep = set(perturbations)
    return {name: {g: row for g, row in table.items() if g in keep} for name, table in tables.items()}


def de_panels(rankings, perturbations, genes, symbols):
    """Columns of the 20 DE genes of each perturbation, with and without the perturbed gene."""
    column = {g: i for i, g in enumerate(genes)}
    top = [[column[g] for g in rankings[p] if g in column][:20] for p in perturbations]
    without_own = [[i for i in c if p not in (genes[i], symbols[i])] for p, c in zip(perturbations, top)]
    return {"20_de": top, "20_de_without_own": without_own}


def build_inputs(args):
    from tfm_perturbation.models.transcriptomics.tabicl_multiview import _normalize_labels
    folder = args.work / args.recipient
    target = Responses(args.work, args.recipient)
    features = prior_blocks(args.presage / "cache", target.labels)
    for line, block in SCREENS.items():
        if line != args.recipient:
            source = Responses(args.work, line)
            shared = [p for p in target.labels if p in source.index]
            features[block] = dict(zip(shared, source[shared]))
    with (folder / "features.pkl").open("wb") as f:
        pickle.dump(features, f, protocol=5)

    rankings = json.loads((folder / "degs" / "merged.degs.json").read_text())
    usable = set().union(*features.values()) & set(target.labels)
    for split in range(5):
        path = args.presage / "splits" / f"nadig_{args.recipient}_random_splits" / f"seed_{split}.json"
        text = path.read_text() if path.exists() else gzip.open(f"{path}.gz", "rt").read()
        released = json.loads(text)
        train = sorted(set(_normalize_labels(released["train"], "control")) & usable)
        test = sorted(set(_normalize_labels(released["test"], "control")) & usable)
        panels = de_panels(rankings, test, target.genes, target.symbols)
        for budget, n in (("32", 32), ("quarter", int(len(train) / 4))):
            # The released model repeats this draw from the fraction of the training perturbations.
            anchors = sorted(np.random.RandomState(42).choice(train, n, replace=False))
            seed = SHUFFLE_SEED[budget] + 10 * RECIPIENTS.index(args.recipient) + split
            maps = shuffle.derangements([np.arange(n)], N_SHUFFLES, np.random.RandomState(seed))
            (folder / f"fold{split + 1}_{budget}.json").write_text(json.dumps({
                "released_split": released, "train_fraction": 0.25 if budget == "quarter" else 32.5 / len(train),
                "anchors": [str(a) for a in anchors], "test": test, "shuffles": maps.tolist(), "panels": panels}))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("responses")
    p.add_argument("--line", choices=RAW, required=True)
    p.add_argument("--raw", type=Path, required=True, help="folder with the downloaded h5ad files")
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--chunk", type=int, default=256, help="cells read at a time")
    p.set_defaults(run=build_responses)
    p = commands.add_parser("inputs")
    p.add_argument("--recipient", choices=RECIPIENTS, required=True)
    p.add_argument("--presage", type=Path, required=True, help="PRESAGE code with its data archive unpacked")
    p.add_argument("--work", type=Path, required=True)
    p.set_defaults(run=build_inputs)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
