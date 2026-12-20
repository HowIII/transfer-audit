#!/usr/bin/env python3
"""Results of PRESAGE, TabICL and retrained STATE from the per-perturbation losses in
results/published_methods/losses.csv.gz. published/README.md describes how the methods were run.

Writes one row for each method, dataset, destination, fold, gene set and loss (summary.csv) and the
comparison of TabICL with copying the responses of another screen (copy_comparison.csv).
"""
import csv
import gzip
from collections import defaultdict

import numpy as np

from transfer_audit import data, report
from transfer_audit.audit import audit, multinomial_counts

LABELS = ("method", "dataset", "source", "destination", "fold", "anchors", "genes", "loss")
SCREENS = ("hepg2", "jurkat", "k562_essential", "k562_genome_wide", "rpe1")


def bootstrap(label, n):
    """Bootstrap counts with the seed used for each experiment. Both directions of a fold share them."""
    method, dataset, fold = label["method"], label["dataset"], int(label["fold"]) - 1
    if method == "state_retrained":
        rng = np.random.Generator(np.random.PCG64(20260719))
        return np.stack([np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(1000)]).astype(float)
    if method == "presage":
        rng = np.random.Generator(np.random.PCG64(20260720 + fold))
    elif dataset == "frangieh":
        rng = np.random.RandomState(20261004)
    else:
        rng = np.random.RandomState(2026100300 + 10 * (label["destination"] == "jurkat") + fold)
    return multinomial_counts(n, rng)


def main():
    groups = defaultdict(list)
    with gzip.open(data.RESULTS / "published_methods" / "losses.csv.gz", "rt") as f:
        for row in csv.DictReader(f):
            groups[tuple(row[k] for k in LABELS)].append(row)
    sizes = {}
    for key, rows in groups.items():
        sizes[key[:6]] = max(sizes.get(key[:6], 0), len(rows))

    summary, comparison = [], []
    for key, rows in groups.items():
        label = dict(zip(LABELS, key))
        losses = {k: np.array([float(r[k]) for r in rows]) for k in rows[0] if k not in LABELS + ("perturbation",) and rows[0][k]}
        # A few perturbations have no gene left once their own gene is removed from the 20 DE genes.
        counts = bootstrap(label, len(rows)) if len(rows) == sizes[key[:6]] else None
        row = report.flat(label, audit(losses, "model", "shuffled", counts))
        row["error_vs_mean"] = 100 * (losses["model"].sum() / losses["mean"].sum() - 1)
        row["shuffled_error_vs_mean"] = 100 * (losses["shuffled"].sum() / losses["mean"].sum() - 1)
        summary.append(row)
        for name in [f"{kind}_{screen}" for screen in SCREENS for kind in ("copy", "shift")]:
            if name in losses:
                difference = losses[name] - losses["model"]
                low, high = np.quantile(counts @ difference / (counts @ losses["no_change"]), [0.025, 0.975])
                comparison.append({**label, "screen": name.split("_", 1)[1], "with_shift": name.startswith("shift"),
                                   "lower_error": "tabicl" if low > 0 else "copy" if high < 0 else "neither"})
    report.write("published_methods", "summary", summary)
    report.write("published_methods", "copy_comparison", comparison)


if __name__ == "__main__":
    main()
