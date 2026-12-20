#!/usr/bin/env python3
"""Expression responses to CRISPRi knockdown in K562, RPE1, HepG2 and Jurkat.

  python data_preparation/crispri_responses.py replogle_concat.h5ad --output data/crispri

In every GEM group with at least 50 non-targeting control cells, the response is the mean
expression of the perturbed cells minus the mean of one half of the control cells. The response of a
perturbation averages its GEM groups, weighted by the number of perturbed cells. The two halves of
the control cells give the two response matrices a and b (perturbations by genes). The script loads
the expression of one line at a time, at most 4.9 GB.
"""
import argparse
from pathlib import Path

import numpy as np

import crispri_cells


def responses(x, cells):
    halves = crispri_cells.control_halves(cells)
    # Control means and the differences are rounded to float32 before averaging.
    control = {gem: [x[rows].mean(axis=0, dtype=float).astype(np.float32) for rows in h]
               for gem, h in halves.items()}
    names = sorted(cells["names"][c] for c in np.unique(cells["codes"]))
    names.remove("non-targeting")
    result = np.empty((2, len(names), x.shape[1]), dtype=np.float32)
    for i, name in enumerate(names):
        rows = np.flatnonzero(cells["codes"] == cells["names"].index(name))
        differences, weights = ([], []), []
        for gem in sorted(control):
            members = rows[cells["gems"][rows] == gem]
            if len(members) == 0:
                continue
            mean = x[members].mean(axis=0, dtype=float)
            for h in (0, 1):
                differences[h].append((mean - control[gem][h]).astype(np.float32))
            weights.append(float(len(members)))
        for h in (0, 1):
            result[h, i] = np.average(np.stack(differences[h]), axis=0, weights=weights)
    return names, result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("h5ad", type=Path)
    parser.add_argument("--output", type=Path, default=Path("data/crispri"))
    parser.add_argument("--lines", nargs="+", choices=crispri_cells.LINES, default=list(crispri_cells.LINES))
    args = parser.parse_args()
    for line in args.lines:
        cells = crispri_cells.annotations(args.h5ad, line)
        names, (a, b) = responses(crispri_cells.expression(args.h5ad, cells), cells)
        folder = args.output / line
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "targets.txt").write_text("\n".join(names) + "\n")
        (folder / "genes.txt").write_text("\n".join(cells["genes"]) + "\n")
        np.save(folder / "delta_mean_log_cell_weighted_control_a.npy", a)
        np.save(folder / "delta_mean_log_cell_weighted_control_b.npy", b)
        print(line, len(names), "perturbations", len(cells["genes"]), "genes")


if __name__ == "__main__":
    main()
