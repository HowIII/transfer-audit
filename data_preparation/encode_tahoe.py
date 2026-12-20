#!/usr/bin/env python3
"""Mean Tahoe-x1 1.3B embeddings of perturbed and control cells for one CRISPRi line.

  PYTHONPATH=tahoe-x1 python data_preparation/encode_tahoe.py k562 replogle_concat.h5ad --model-dir 1b-model

The script encodes 24 cells of every perturbation and all control cells of the two control halves.
The cell embedding is the output of the CLS token, scaled to unit length, and the saved arrays are
the means within each group. The expressed genes of a cell are binned into 51 levels. The model
receives at most 1,023 genes per cell, in an order fixed by a hash of the cell barcode and the gene.
PYTHONPATH points to a checkout of the tahoe-x1 repository. The run needs a GPU and flash-attn.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf
from safetensors.torch import load_file
from tahoe_x1.data.collator import binning
from tahoe_x1.model import ComposerTX

import crispri_cells

# The first part of the string that is hashed to order the genes (SHA-256 of model.safetensors).
ORDER_KEY = "21f2afc7ee5ec88cadddd6743188aea590b89306c8f2538e137bf9dcacfc0260"
CLS_TOKEN, PAD_TOKEN, PAD_VALUE = 1, 0, -2.0
N_BINS, MAX_LENGTH = 51, 1024
BATCH_SIZE = 16
REPO = Path(__file__).resolve().parents[1]


def gene_table(model_dir, genes):
    """Columns of the expression matrix that Tahoe-x1 knows, with Ensembl IDs and token IDs."""
    with open(Path(__file__).with_name("tahoe_genes.csv")) as f:
        ensembl = {row["symbol"]: row["ensembl_id"] for row in csv.DictReader(f)}
    vocabulary = json.loads((model_dir / "vocab.json").read_text())
    columns = np.array([i for i, g in enumerate(genes) if g in ensembl])
    ids = np.array([ensembl[genes[i]] for i in columns])
    return columns, ids, np.array([vocabulary[i] for i in ids])


def model_input(values, barcode, ids, tokens, view):
    """Token and value sequence of one cell. view selects one of the gene orders."""
    expressed = values > 0
    bins = binning(torch.from_numpy(values[expressed]), n_bins=N_BINS, right=False).numpy()
    prefix = f"{ORDER_KEY}\0{barcode}\0{view}\0"
    keys = [hashlib.sha256((prefix + i).encode()).digest() for i in ids[expressed]]
    order = sorted(range(len(keys)), key=keys.__getitem__)[:MAX_LENGTH - 1]
    sequence = np.full(MAX_LENGTH, PAD_TOKEN)
    levels = np.full(MAX_LENGTH, PAD_VALUE, dtype=np.float32)
    sequence[0] = CLS_TOKEN
    sequence[1:len(order) + 1] = tokens[expressed][order]
    levels[1:len(order) + 1] = bins[order]
    return sequence, levels


def load_model(model_dir, device="cuda"):
    config = OmegaConf.load(model_dir / "model_config.yml")
    config["do_mlm"] = False
    config["return_gene_embeddings"] = False
    model = ComposerTX(model_config=config, collator_config=OmegaConf.load(model_dir / "collator_config.yml"))
    model.load_state_dict(load_file(model_dir / "model.safetensors"), strict=True)
    return model.to(device).eval()


def encode(model, x, barcodes, ids, tokens, device="cuda"):
    embeddings = []
    for start in range(0, len(x), BATCH_SIZE):
        # The paper's run put two gene orders of every cell into the batch and used the first one.
        # Keeping both leaves the batch shape, and with it the rounding, unchanged.
        inputs = [model_input(values, barcode, ids, tokens, view)
                  for values, barcode in zip(x[start:start + BATCH_SIZE], barcodes[start:start + BATCH_SIZE])
                  for view in (0, 1)]
        sequence, levels = (torch.from_numpy(np.stack(part)).to(device) for part in zip(*inputs))
        with torch.inference_mode(), torch.amp.autocast(device_type=device, dtype=torch.bfloat16):
            output = model.model(genes=sequence, values=levels,
                                 gen_masks=torch.zeros_like(sequence, dtype=torch.bool),
                                 key_padding_mask=sequence != PAD_TOKEN, skip_decoders=True)
            cells = torch.nn.functional.normalize(output["cell_emb"].to(torch.float32), p=2, dim=1)
        embeddings.append(cells[::2].cpu().numpy())
    return np.concatenate(embeddings)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("line", choices=crispri_cells.LINES)
    parser.add_argument("h5ad", type=Path)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("data/encoders/tahoe"))
    args = parser.parse_args()
    torch.set_float32_matmul_precision("high")

    dataset = crispri_cells.LINES[args.line]
    perturbations = (REPO / "data" / "splits" / f"{dataset}_perturbations.txt").read_text().split()
    x, barcodes, genes, n_control_a = crispri_cells.encoder_input(args.h5ad, args.line, perturbations)
    columns, ids, tokens = gene_table(args.model_dir, genes)
    embeddings = encode(load_model(args.model_dir), x[:, columns], barcodes, ids, tokens)
    crispri_cells.save_group_means(args.output / f"{args.line}.npz", embeddings, perturbations, n_control_a)


if __name__ == "__main__":
    main()
