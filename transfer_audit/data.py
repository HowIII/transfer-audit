"""Loading of the prepared response matrices. See data/README.md for how to build them."""
import json
import os
from functools import lru_cache
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("TRANSFER_AUDIT_DATA", REPO / "data"))
RESULTS = Path(os.environ.get("TRANSFER_AUDIT_RESULTS", REPO / "results"))

# CRISPRi datasets. Each line is the source once and the destination once.
DIRECTIONS = {"replogle": (("k562", "rpe1"), ("rpe1", "k562")),
              "nadig": (("hepg2", "jurkat"), ("jurkat", "hepg2"))}


def perturbations(dataset):
    return (REPO / "data" / "splits" / f"{dataset}_perturbations.txt").read_text().split()


@lru_cache(maxsize=None)
def _line(line):
    folder = DATA / "crispri" / line
    names = (folder / "targets.txt").read_text().splitlines()
    genes = (folder / "genes.txt").read_text().splitlines()
    halves = [np.load(folder / f"delta_mean_log_cell_weighted_control_{h}.npy") for h in "ab"]
    return names, genes, halves


@lru_cache(maxsize=None)
def crispri(dataset, source, destination):
    """Responses of the perturbations measured in both lines.

    x averages the two control halves; y[0] and y[1] use one half each; own is the column of the
    perturbed gene.
    """
    names = perturbations(dataset)
    source_names, genes, source_halves = _line(source)
    destination_names, destination_genes, destination_halves = _line(destination)
    assert genes == destination_genes
    rows = {n: i for i, n in enumerate(source_names)}
    source_rows = [rows[n] for n in names]
    rows = {n: i for i, n in enumerate(destination_names)}
    destination_rows = [rows[n] for n in names]
    a, b = (h[source_rows].astype(float) for h in source_halves)
    column = {g: i for i, g in enumerate(genes)}
    return {"names": names, "genes": genes, "x": 0.5 * (a + b),
            "y": [h[destination_rows].astype(float) for h in destination_halves],
            "own": np.array([column[n] for n in names])}


def encoder_features(encoder, source, destination):
    """Features of a frozen encoder for one direction, one matrix per control half.

    The source response in the embedding space, its product with the embedding of the destination
    control cells, and the difference between the two control embeddings.
    """
    with np.load(DATA / "encoders" / encoder / f"{source}.npz") as s, \
            np.load(DATA / "encoders" / encoder / f"{destination}.npz") as d:
        perturbed = s["target_mean_view0"].astype(float)
        source_control = s["control_mean_view0"].astype(float)
        destination_control = d["control_mean_view0"].astype(float)
        names = [str(n) for n in s["target_names"]]
    features = []
    for half in range(2):
        response = perturbed - source_control[half]
        shift = np.broadcast_to(destination_control[half] - source_control[half], response.shape)
        features.append(np.concatenate([response, response * destination_control[half], shift], axis=1))
    return names, features


def sciplex3():
    """Responses (contexts, drugs, genes) with context and drug names."""
    folder = DATA / "sciplex3"
    return (np.load(folder / "responses.npy").astype(float), json.loads((folder / "contexts.json").read_text()),
            json.loads((folder / "drugs.json").read_text()))


def drugmatrix():
    """Responses {tissue: (control halves, compounds, probes)} and the compound splits."""
    splits = json.loads((REPO / "data" / "splits" / "drugmatrix.json").read_text())
    n = len(splits["compounds"])
    responses = {t: np.stack([np.fromfile(DATA / "drugmatrix" / f"{t}_{h}.f64", dtype="<f8").reshape(n, -1)
                              for h in "ab"]) for t in ("liver", "kidney")}
    return responses, splits
