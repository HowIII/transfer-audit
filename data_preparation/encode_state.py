#!/usr/bin/env python3
"""Mean STATE SE-600M embeddings of perturbed and control cells for one CRISPRi line.

  python data_preparation/encode_state.py k562 replogle_concat.h5ad --model-dir SE-600M

The script encodes 24 cells of every perturbation and all control cells of the two control halves,
and averages the first 2,048 embedding dimensions within each group. The last 10 dimensions, which
describe the dataset, are left out. The random seed fixes the order of tied genes and the sampled
unexpressed genes. The run needs the arc-state package and a GPU.
"""
import argparse
import os
import random
import tempfile
from pathlib import Path

import anndata
import numpy as np
import pandas as pd

import crispri_cells

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import torch
from omegaconf import OmegaConf
from safetensors.torch import load_file
from state.emb.inference import Inference
from state.emb.nn.model import StateEmbeddingModel
from state.emb.utils import get_precision_config

SEED = 2026071701
BATCH_SIZE = 8
N_DIMENSIONS = 2048
REPO = Path(__file__).resolve().parents[1]


def load_model(folder):
    config = OmegaConf.load(folder / "config.yaml")
    proteins = torch.load(folder / "protein_embeddings.pt", weights_only=False, map_location="cpu")
    model = StateEmbeddingModel(
        token_dim=config.tokenizer.token_dim, d_model=config.model.emsize, nhead=config.model.nhead,
        d_hid=config.model.d_hid, nlayers=config.model.nlayers, output_dim=config.model.output_dim,
        dropout=0.0, compiled=False, cfg=config, emb_cnt=len(proteins),
        emb_size=config.embeddings[config.embeddings.current].size)
    model.pe_embedding = torch.nn.Embedding.from_pretrained(torch.vstack(list(proteins.values())), freeze=True)
    model.load_state_dict(load_file(folder / "model.safetensors"), strict=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device=device, dtype=get_precision_config(device_type=device)).eval()
    model.protein_embeds = proteins
    inference = Inference(cfg=config, protein_embeds=proteins)
    inference.model = model
    return inference


def encode(inference, x, barcodes, genes):
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "cells.h5ad")
        anndata.AnnData(X=x, obs=pd.DataFrame(index=barcodes), var=pd.DataFrame(index=genes)).write_h5ad(path)
        random.seed(SEED)
        np.random.seed(SEED)
        torch.manual_seed(SEED)
        embeddings = inference.encode_adata(input_adata_path=path, batch_size=BATCH_SIZE)
    return embeddings[:, :N_DIMENSIONS]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("line", choices=crispri_cells.LINES)
    parser.add_argument("h5ad", type=Path)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("data/encoders/state"))
    args = parser.parse_args()
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False

    dataset = crispri_cells.LINES[args.line]
    perturbations = (REPO / "data" / "splits" / f"{dataset}_perturbations.txt").read_text().split()
    x, barcodes, genes, n_control_a = crispri_cells.encoder_input(args.h5ad, args.line, perturbations)
    embeddings = encode(load_model(args.model_dir), x, barcodes, genes)
    crispri_cells.save_group_means(args.output / f"{args.line}.npz", embeddings, perturbations, n_control_a)


if __name__ == "__main__":
    main()
