"""Gene weights and squared-error losses."""
import numpy as np


def inverse_variance_weights(x_train):
    """Inverse variance of each gene across source responses, clipped at the 5th and 95th percentiles."""
    variance = np.var(np.asarray(x_train, dtype=float), axis=0, ddof=1)
    low, high = np.quantile(variance[variance > np.finfo(float).eps], [0.05, 0.95])
    return 1.0 / np.clip(variance, low, high)


def loss(prediction, truth, weights, own=None):
    """Weighted squared error of each held-out perturbation.

    own[t] is the column of the perturbed gene of perturbation t, which is left out of the sum.
    """
    error2 = (np.asarray(prediction, dtype=float) - truth) ** 2 * weights
    total = error2.sum(axis=-1)
    if own is not None:
        total = total - error2[..., np.arange(len(own)), own]
    return total


class LinearLoss:
    """Loss of predictions offset + C @ rows for many coefficient matrices C.

    Kernel and ridge predictions are linear in the anchor responses, so a shuffle only permutes the
    columns of C. Expanding the square once makes each further shuffle independent of the number of genes.
    """

    def __init__(self, offset, rows, truth, weights, own=None):
        error = np.asarray(offset, dtype=float) - truth
        weighted_rows = rows * weights
        self.constant = loss(offset, truth, weights, own)
        self.linear = error @ weighted_rows.T
        self.gram = weighted_rows @ rows.T
        self.own = None
        if own is not None:
            index = np.arange(len(own))
            self.own = (rows[:, own].T, weights[own])
            self.linear = self.linear - (error[index, own] * weights[own])[:, None] * rows[:, own].T

    def __call__(self, coefficients):
        """coefficients: (..., perturbations, rows). Returns (..., perturbations)."""
        c = np.asarray(coefficients)
        total = self.constant + 2 * np.einsum("...tr,tr->...t", c, self.linear)
        total = total + np.einsum("...tr,...tr->...t", c @ self.gram, c)
        if self.own is not None:
            rows, weights = self.own
            total = total - weights * np.einsum("...tr,tr->...t", c, rows) ** 2
        return total
