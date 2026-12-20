#!/usr/bin/env python3
"""Affine and RBF adapters between rat liver and kidney (DrugMatrix), 16 anchors, 400 distinct shuffles."""
import numpy as np

from transfer_audit import adapters, data, report, shuffle
from transfer_audit.audit import audit
from transfer_audit.losses import inverse_variance_weights

N_SHUFFLES = 400


def distinct_shuffles(groups, rng):
    """Derangements within groups, keeping only maps that have not been drawn before."""
    maps = []
    while len(maps) < N_SHUFFLES:
        m = shuffle.derangements(groups, 1, rng)[0].tolist()
        if m not in maps:
            maps.append(m)
    return np.array(maps)


def main():
    responses, splits = data.drugmatrix()
    compounds = splits["compounds"]
    index = {c: i for i, c in enumerate(compounds)}
    folds = np.array([splits["fold_of_compound"][c] for c in compounds])
    tissues = ("liver", "kidney")
    totals = {}
    for panel in splits["panels"]:
        fold, draw = panel["fold"], panel["draw"]
        anchors = np.array([index[c] for c in panel["anchors"]])
        held_out, train = np.flatnonzero(folds == fold), np.flatnonzero(folds != fold)
        maps = {"global": distinct_shuffles([np.arange(16)], np.random.default_rng(
            shuffle.seed_from(f"DM47_V1:global:fold={fold}:draw={draw}")))}
        for source, destination in (tissues, tissues[::-1]):
            x, y = responses[source].mean(axis=0), responses[destination]
            # Ten strata of two would allow a single shuffle, so the strata here are quartiles.
            strength = np.sqrt(np.mean(x[anchors] ** 2, axis=1))
            order = sorted(range(16), key=lambda i: (strength[i], panel["anchors"][i]))
            maps["stratified"] = distinct_shuffles(np.array(order).reshape(4, 4), np.random.default_rng(
                shuffle.seed_from(f"DM47_V1:quartile:source={source}:target={destination}:fold={fold}:draw={draw}")))
            weights = inverse_variance_weights(x[train])
            x_a, x_e = x[anchors], x[held_out]
            operator = adapters.rbf_operator(x_a, x_e, weights)
            for fit, score in ((0, 1), (1, 0)):
                y_a, y_e = y[fit, anchors], y[score, held_out]
                for loss, w in (("weighted", weights), ("unweighted", np.ones_like(weights))):
                    values = adapters.reference_losses(x_a, y_a, x_e, y_e, w)
                    for kind, m in maps.items():
                        values["affine"], shuffled = adapters.affine(x_a, y_a, x_e, y_e, w, 0.01, m)
                        values[f"affine_{kind}"] = shuffled.mean(axis=0)
                        values["rbf"], shuffled = adapters.rbf(x_a, y_a, x_e, y_e, w, m, operator=operator)
                        values[f"rbf_{kind}"] = shuffled.mean(axis=0)
                    for key, v in values.items():
                        totals.setdefault((f"{source}_to_{destination}", loss, key), np.zeros(len(compounds)))[held_out] += v

    # Compounds are resampled within folds.
    rng = np.random.default_rng(shuffle.seed_from("DM47_V2:compound_bootstrap"))
    counts = np.zeros((1000, len(compounds)))
    for fold in range(5):
        members = np.flatnonzero(folds == fold)
        counts[:, members] = rng.multinomial(len(members), np.ones(len(members)) / len(members), size=1000)
    directions = list(dict.fromkeys(k[0] for k in totals))
    summary, per_compound = [], []
    for scope, use in [(d, [d]) for d in directions] + [("both", directions)]:
        for loss in ("weighted", "unweighted"):
            losses = {k[2]: sum(totals[d, loss, k[2]] for d in use) for k in totals if k[:2] == (use[0], loss)}
            for model in ("affine", "rbf"):
                for kind in ("global", "stratified"):
                    summary.append(report.flat({"direction": scope, "loss": loss, "model": model, "shuffle": kind},
                                               audit(losses, model, f"{model}_{kind}", counts)))
            if scope != "both":
                per_compound += [{"direction": scope, "loss": loss, "compound": c,
                                  **{k: float(v[i]) for k, v in losses.items()}} for i, c in enumerate(compounds)]
    report.write("drugmatrix", "summary", summary)
    report.write("drugmatrix", "losses", per_compound)


if __name__ == "__main__":
    main()
