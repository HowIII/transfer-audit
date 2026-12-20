#!/usr/bin/env python3
"""Expression responses to 177 drugs in A549, K562 and MCF7 (sci-Plex 3).

  python data_preparation/sciplex3_responses.py SrivatsanTrapnell2020_sciplex3.h5ad --output data/sciplex3

The cells were treated for 24 hours at 10,000 nM. Counts are scaled to 10,000 per cell and
transformed by log(1 + x). In each of the two replicates the response is the mean over the treated
well minus the mean over the vehicle wells of the same plate, and the final response is the mean of
the two replicates. A drug is kept if every treated well has at least 20 cells and every matched
vehicle group at least 100 cells, in all three lines and both replicates.
"""
import argparse
import json
from pathlib import Path

import anndata
import numpy as np

LINES = ["A549", "K562", "MCF7"]
REPLICATES = ["rep1", "rep2"]
HOURS, DOSE = 24.0, 10_000.0
MIN_TREATED, MIN_VEHICLE = 20, 100


def mean_log_expression(x):
    """Mean over cells of log(1 + 10,000 * count / library size)."""
    x = x.tocsr()
    x.sort_indices()
    scale = 10_000.0 / np.asarray(x.sum(axis=1), dtype=float).ravel()
    x = x.astype(float)
    x.data = np.log1p(x.data * np.repeat(scale, np.diff(x.indptr)))
    return np.asarray(x.mean(axis=0)).ravel()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("h5ad", type=Path)
    parser.add_argument("--output", type=Path, default=Path("data/sciplex3"))
    args = parser.parse_args()

    data = anndata.read_h5ad(args.h5ad, backed="r")
    obs = data.obs.reset_index(drop=True)
    obs = obs[obs["cell_line"].isin(LINES) & (obs["time"] == HOURS)]
    control = obs["perturbation"] == "control"
    treated = obs[~control & (obs["dose_value"] == DOSE)]
    vehicle = obs[control & (obs["dose_value"] == 0) & (obs["target"] == "Vehicle")]
    keys = ["cell_line", "plate", "replicate"]
    vehicle = {k: g.index.to_numpy() for k, g in vehicle.groupby(keys, observed=True)}
    wells = {}
    for (drug, line, plate, replicate), g in treated.groupby(["perturbation", *keys], observed=True):
        assert (drug, line, replicate) not in wells and g["well"].nunique() == 1
        wells[drug, line, replicate] = g.index.to_numpy(), (line, plate, replicate)

    def enough_cells(drug):
        pairs = [wells[drug, line, replicate] for line in LINES for replicate in REPLICATES]
        return all(len(rows) >= MIN_TREATED and len(vehicle[key]) >= MIN_VEHICLE for rows, key in pairs)

    drugs = sorted(d for d in {w[0] for w in wells} if enough_cells(d))
    vehicle_mean = {}
    responses = np.empty((len(LINES), len(drugs), data.n_vars))
    for i, line in enumerate(LINES):
        for j, drug in enumerate(drugs):
            differences = []
            for replicate in REPLICATES:
                rows, key = wells[drug, line, replicate]
                if key not in vehicle_mean:
                    vehicle_mean[key] = mean_log_expression(data.X[vehicle[key]])
                differences.append(mean_log_expression(data.X[rows]) - vehicle_mean[key])
            responses[i, j] = (differences[0] + differences[1]) / 2

    args.output.mkdir(parents=True, exist_ok=True)
    np.save(args.output / "responses.npy", responses)
    (args.output / "contexts.json").write_text(json.dumps(LINES, indent=2) + "\n")
    (args.output / "drugs.json").write_text(json.dumps(drugs, indent=2) + "\n")
    print(*responses.shape)


if __name__ == "__main__":
    main()
