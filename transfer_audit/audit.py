"""Parts of the gain over source copy with bootstrap intervals."""
import numpy as np


def multinomial_counts(n, rng, n_boot=1000):
    """Bootstrap counts of n held-out perturbations."""
    return rng.multinomial(n, np.full(n, 1.0 / n), size=n_boot).astype(float)


def audit(losses, model, shuffled=None, counts=None, scale=100.0):
    """Gain, its parts and the dependence on the correspondence, in percent of the source-copy loss.

    losses: dict of per-perturbation losses summed over directions, halves and anchor draws. It needs
    "copy", "mean" and `model`, and "no_change" and `shuffled` (averaged over shuffles) where available.
      G  gain over source copy                    (copy - model) / copy
      U  gain over the mean of the anchors        (mean - model) / copy
      I  dependence on the correspondence         (shuffled - model) / copy
      T  perturbation-specific improvement        max(0, min(U, I))
    Intervals resample perturbations and keep the fitted models fixed.
    """
    copy = losses["copy"]

    def part(a, b):
        difference = losses[a] - losses[b]
        value = {"value": scale * difference.sum() / copy.sum()}
        if counts is not None:
            low, high = np.quantile((counts @ difference) / (counts @ copy), [0.025, 0.975])
            value["low"], value["high"] = scale * low, scale * high
        return value

    out = {"G": part("copy", model), "mean": part("copy", "mean"), "U": part("mean", model)}
    if "no_change" in losses:
        out["no_change"] = part("copy", "no_change")
    if shuffled is not None:
        out["G_shuffled"] = part("copy", shuffled)
        out["I"] = part(shuffled, model)
        out["T"] = {"value": max(0.0, min(out["U"]["value"], out["I"]["value"]))}
    return out
