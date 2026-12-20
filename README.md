# Few-shot transfer of perturbation responses: audit code and results

Code, data splits, shuffle assignments and result tables for

> Zheyu Zhang, Yuanhao Huang, Jie Liu. Few-Shot Adaptation Gain Cannot by Itself Identify
> Perturbation-Specific Transfer: A Correspondence-Breaking Audit. KDD 2027, AI for Sciences track.

A few-shot transfer model predicts the response to a perturbation in a new cell context from the response in a
screened context and a small number of anchors, which are perturbations measured in both. Its gain over copying
the source response has three parts: the gain from discarding the source response (predicting no change), the
gain from the average response in the new context (the mean of the anchors), and the gain that is specific to the
perturbation. The audit measures the last part in two ways. It compares the model with the mean of the anchors,
and it refits the model after shuffling which source response is paired with which anchor response.

## Audit your own model

The audit needs the loss of each held-out perturbation for source copy, no change, the mean of the anchors, your
model, and your model refitted on shuffled anchors.

```python
import numpy as np
from transfer_audit import shuffle
from transfer_audit.adapters import reference_losses
from transfer_audit.audit import audit, multinomial_counts
from transfer_audit.losses import inverse_variance_weights, loss

# x: source responses, y: responses in the new context, both (perturbations, genes)
rng = np.random.default_rng(0)
maps = shuffle.derangements(shuffle.strength_strata(x[anchors]), 100, rng)   # shuffles within response strength
weights = inverse_variance_weights(x[train])                                 # train: all perturbations not held out

losses = reference_losses(x[anchors], y[anchors], x[held_out], y[held_out], weights)
fit_and_predict = ...                      # your model: (x_anchor, y_anchor, x_held_out) -> predictions
losses["model"] = loss(fit_and_predict(x[anchors], y[anchors], x[held_out]), y[held_out], weights)
losses["shuffled"] = np.mean([
    loss(fit_and_predict(x[anchors], y[anchors[m]], x[held_out]), y[held_out], weights) for m in maps], axis=0)

print(audit(losses, "model", "shuffled", multinomial_counts(len(held_out), rng)))
```

The output is in percent of the loss of source copy: `G` is the gain over source copy, `no_change` and `mean` are
the gains of these two predictors, `U` is the gain of the model over the mean of the anchors, `I` is the increase
of the loss after shuffling, and `T` is the smaller of `U` and `I`, or zero if one of them is negative. `low` and
`high` are the ends of the 95% bootstrap interval over held-out perturbations.

## Repository

| Path | Content |
|---|---|
| `transfer_audit/` | losses, shuffles, adapters and the audit; needs only numpy |
| `experiments/` | one script per experiment, writes to `results/` |
| `results/` | summaries and losses per perturbation behind the tables and figures |
| `paper/` | prints the table rows and draws the figures from `results/` |
| `data/splits/` | perturbations of each dataset, DrugMatrix samples and splits |
| `data_preparation/` | from the public files to the response matrices, see [data/README.md](data/README.md) |
| `published/` | PRESAGE, TabICL and the retraining of STATE, with their anchors, folds and shuffles |
| `tests/` | tests of the library on synthetic data |

## Tables and figures

```bash
pip install -e ".[figures,test]"
pytest
python paper/tables.py                  # rows of Tables 3 to 11
python paper/figures.py --out figures   # Figures 2 to 6
```

Both scripts read only the files in `results/`, so they run without the data.

| In the paper | Script | Results |
|---|---|---|
| Tables 3, 4 and 8, Figures 2, 3 and 5 | `crispri_affine_rbf.py`, `crispri_ridge.py` | `crispri_affine_rbf/`, `crispri_ridge/` |
| Figure 4 (ridge penalty) | `crispri_ridge.py` | `crispri_ridge/`, rows with `experiment=penalty_path` |
| Affine adapter with all anchors | `crispri_affine_rbf.py --all-anchors` | `crispri_all_anchors/` |
| Affine adapter with penalty 0.01 | `crispri_affine_rbf.py --penalty 0.01` | `crispri_affine_rbf_penalty_0.01/` |
| Tables 5, 6 and 9, Figure 6 | `published_methods.py` | `published_methods/` |
| Table 7 | `sciplex3.py`, `drugmatrix.py`, `published_methods.py` | `sciplex3/`, `drugmatrix/`, `published_methods/` |
| Table 10 (number of anchors) | `crispri_ridge.py`, `sciplex3.py` | `crispri_ridge/`, `sciplex3/` |
| 20 resamples of the measured cells | `cell_resampling.py` | `cell_resampling/` |
| Table 11 and Section 4.8 (simulations) | `simulation.py` | `simulation/` |

## Run the experiments

Prepare the data as described in [data/README.md](data/README.md). `TRANSFER_AUDIT_DATA` selects another data
directory and `TRANSFER_AUDIT_RESULTS` another output directory. Then, for example,

```bash
python experiments/crispri_affine_rbf.py --workers 4
```

| Script | Time |
|---|---|
| `crispri_affine_rbf.py` | 1 minute, 5 processes |
| `crispri_affine_rbf.py --all-anchors` | 2 minutes, 4 processes |
| `crispri_ridge.py` | 5 minutes, 5 processes |
| `sciplex3.py` | 17 minutes, 8 processes |
| `drugmatrix.py` | 2 minutes |
| `cell_resampling.py` | 11 minutes for the four lines, then 5 minutes with 3 processes; reads `replogle_concat.h5ad` |
| `simulation.py` | 10 minutes, 6 processes |
| `published_methods.py` | a few seconds, reads `results/published_methods/losses.csv.gz` |

The times are for one 12-core node with one thread per process (`OMP_NUM_THREADS=1`). Folds, anchors, shuffles and
bootstrap samples are drawn from fixed seeds, so a rerun gives the same numbers up to floating-point error. The
results were produced with Python 3.12.2 and numpy 1.26.4.

## Result files

`summary.csv` holds the values of the audit with the names listed above. `direction=both` pools the two directions
of a dataset. `loss` is `weighted` for the primary loss, with inverse-variance gene weights, or `unweighted`.
`shuffle` is `stratified` within groups of similar source response strength or `global`.

`losses.csv` holds one row per perturbation, with the loss of each predictor summed over control halves and anchor
draws. Columns that end in `_stratified` and `_global` are averages over the shuffles. `shift` is source copy plus the
mean difference of the anchors.

## License

MIT, see [LICENSE](LICENSE).
