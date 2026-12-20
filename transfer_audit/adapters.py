"""Reference predictors and adapters.

x: source responses, y: destination responses, both (perturbations, genes).
Every adapter returns the loss of the fit on the correct pairs and on each shuffle in `maps`,
where the pairs of a shuffle are (x_anchor[s], y_anchor[map[s]]).
"""
import numpy as np

from .losses import LinearLoss, loss


def reference_losses(x_anchor, y_anchor, x_eval, y_eval, weights, own=None):
    """Source copy, no change, mean of the anchor responses, and source copy plus a constant shift."""
    mean = y_anchor.mean(axis=0)
    predictions = {"copy": x_eval,
                   "no_change": np.zeros_like(y_eval),
                   "mean": np.broadcast_to(mean, y_eval.shape),
                   "shift": x_eval + mean - x_anchor.mean(axis=0)}
    return {name: loss(p, y_eval, weights, own) for name, p in predictions.items()}


def affine_slopes(x_anchor, y_anchor, penalty, maps=None):
    """Coefficients b_g for the correct pairs or for each shuffle."""
    xc = x_anchor - x_anchor.mean(axis=0)
    yc = y_anchor - y_anchor.mean(axis=0)
    xx = np.sum(xc * xc, axis=0)
    if maps is None:
        return (np.sum(xc * yc, axis=0) - xx) / (xx + penalty)
    return np.stack([(np.einsum("sg,sg->g", xc, yc[m]) - xx) / (xx + penalty) for m in maps])


def affine(x_anchor, y_anchor, x_eval, y_eval, weights, penalty, maps, own=None):
    """Per-gene affine correction of the source response, y = x + a_g + b_g x."""
    x_mean = x_anchor.mean(axis=0)
    base = x_eval + y_anchor.mean(axis=0) - x_mean
    xc = x_eval - x_mean

    def score(slopes):
        # Expand (base + b * xc - y)^2 in b so that all shuffles are scored with matrix products.
        error = base - y_eval
        total = (error ** 2 @ weights)[:, None] + 2 * (error * xc) @ (slopes * weights).T \
            + xc ** 2 @ (slopes ** 2 * weights).T
        if own is not None:
            row = np.arange(len(own))
            total = total - weights[own, None] * (error[row, own, None] + xc[row, own, None] * slopes[:, own].T) ** 2
        return total.T

    return (score(affine_slopes(x_anchor, y_anchor, penalty)[None])[0],
            score(affine_slopes(x_anchor, y_anchor, penalty, maps)))


def _distances(a, b, weights):
    w = weights / weights.sum()
    return np.stack([((b - row) ** 2) @ w for row in a])


def rbf_operator(x_anchor, x_eval, weights, penalty=0.01):
    """Matrix that maps the centered anchor residuals to the correction of each held-out perturbation."""
    n = len(x_anchor)
    d = _distances(x_anchor, x_anchor, weights)
    upper = d[np.triu_indices(n, k=1)]
    bandwidth = np.median(upper[upper > 0])
    k = np.exp(-d / (2 * bandwidth))
    k_eval = np.exp(-_distances(x_eval, x_anchor, weights) / (2 * bandwidth))
    center = np.eye(n) - 1.0 / n
    k_eval = (k_eval - k.mean(axis=0)) @ center
    return np.linalg.solve(center @ k @ center + penalty * np.eye(n), k_eval.T).T @ center


def rbf(x_anchor, y_anchor, x_eval, y_eval, weights, maps, own=None, operator=None):
    """Centered kernel ridge regression of y - x on the source responses, added to the source response.

    weights are the gene weights of the loss. Pass `operator` when the kernel uses other weights.
    """
    if operator is None:
        operator = rbf_operator(x_anchor, x_eval, weights)
    xc = x_anchor - x_anchor.mean(axis=0)
    yc = y_anchor - y_anchor.mean(axis=0)
    offset = x_eval + y_anchor.mean(axis=0) - x_anchor.mean(axis=0) - operator @ xc
    score = LinearLoss(offset, yc, y_eval, weights, own)
    return score(operator), score(permute_columns(operator, maps))


def permute_columns(operator, maps):
    """operator @ y[m] == permute_columns(operator, [m])[0] @ y, for every map m."""
    return np.moveaxis(operator[:, np.argsort(maps, axis=1)], 1, 0)


class JointRidge:
    """Ridge head fitted jointly on several directions, with a separate intercept for each direction.

    features: one (anchors, p) matrix per direction. `blocks` lists column ranges that are each scaled
    to unit root mean square over the centered anchor features of all directions.
    """

    def __init__(self, train_features, eval_features, penalty, blocks=None):
        means = [f.mean(axis=0) for f in train_features]
        design = np.vstack([f - m for f, m in zip(train_features, means)]).astype(float)
        evaluation = [np.array(f - m, dtype=float) for f, m in zip(eval_features, means)]
        for start, stop in blocks or [(0, design.shape[1])]:
            scale = np.sqrt(np.mean(design[:, start:stop] ** 2))
            if scale > np.finfo(float).eps:
                design[:, start:stop] /= scale
                for f in evaluation:
                    f[:, start:stop] /= scale
        self.kernel = design @ design.T
        self.cross = [f @ design.T for f in evaluation]
        self.set_penalty(penalty)

    def set_penalty(self, value):
        system = self.kernel + value * np.eye(len(self.kernel))
        self.operators = [np.linalg.solve(system, c.T).T for c in self.cross]
        return self

    def scorer(self, y_anchor, y_eval, weights, own):
        """Function that returns the loss of each held-out perturbation, one array per direction.

        Without an argument it scores the correct pairs, shape (1, held-out). With one (shuffles, anchors)
        array per direction it scores the shuffles, which are applied to all directions jointly. The
        function uses the current penalty, so it can be called again after `set_penalty`.
        """
        centered = np.vstack([y - y.mean(axis=0) for y in y_anchor])
        first = np.cumsum([0] + [len(y) for y in y_anchor])
        losses = [LinearLoss(np.broadcast_to(a.mean(axis=0), t.shape), centered, t, w, o)
                  for a, t, w, o in zip(y_anchor, y_eval, weights, own)]

        def score(maps=None):
            if maps is None:
                return [f(operator)[None] for f, operator in zip(losses, self.operators)]
            joint = np.concatenate([m + start for m, start in zip(maps, first)], axis=1)
            return [f(permute_columns(operator, joint)) for f, operator in zip(losses, self.operators)]

        return score
